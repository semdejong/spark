from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder.appName("mbd_project_v2_final").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.shuffle.partitions", "400")

ROOT = "/user/s3445240/Project_v2"

DATA_GLOB = f"{ROOT}/data/*.csv"

CP_DF_REG = f"{ROOT}/checkpoints/df_reg"
CP_DF_REG_STABLE = f"{ROOT}/checkpoints/df_reg_stable"

OUT_CORR_20D = f"{ROOT}/results/df_corr_20d"
OUT_CORR_60D = f"{ROOT}/results/df_corr_60d"
OUT_CORR_120D = f"{ROOT}/results/df_corr_120d"

OUT_SUM_20D = f"{ROOT}/results/regime_summary_20d"
OUT_SUM_60D = f"{ROOT}/results/regime_summary_60d"
OUT_SUM_120D = f"{ROOT}/results/regime_summary_120d"

OUT_SUM_20D_CSV = f"{ROOT}/results/regime_summary_20d_csv"
OUT_SUM_60D_CSV = f"{ROOT}/results/regime_summary_60d_csv"
OUT_SUM_120D_CSV = f"{ROOT}/results/regime_summary_120d_csv"

OUT_DAILY_BY_REGIME_60D_CSV = f"{ROOT}/results/daily_avg_corr_by_regime_60d_csv"
OUT_DAILY_OVERALL_60D_CSV = f"{ROOT}/results/daily_avg_corr_overall_60d_csv"
OUT_DAILY_BY_REGIME_120D_CSV = f"{ROOT}/results/daily_avg_corr_by_regime_120d_csv"
OUT_DAILY_OVERALL_120D_CSV = f"{ROOT}/results/daily_avg_corr_overall_120d_csv"

MIN_OBS = 4000
STABLE_THRESHOLD = 140

df_raw = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(DATA_GLOB)
)

df = (
    df_raw
    .withColumn("date", F.to_date(F.col("Date")))
    .withColumnRenamed("Close", "close")
    .withColumnRenamed("Volume", "volume")
    .select("date", "etf", "close", "volume")
)

df = df.dropna(subset=["date", "etf", "close"])

df = (
    df
    .withColumn("close", F.col("close").cast("double"))
    .withColumn("volume", F.col("volume").cast("long"))
)

df = df.dropna(subset=["close"])

w_etf = Window.partitionBy("etf").orderBy("date")

df_ret = (
    df
    .withColumn("close_lag", F.lag("close").over(w_etf))
    .withColumn("log_return", F.log(F.col("close") / F.col("close_lag")))
    .dropna(subset=["log_return"])
    .select("date", "etf", "log_return", "volume")
)

w_vol = Window.partitionBy("etf").orderBy("date").rowsBetween(-19, 0)

df_vol = (
    df_ret
    .withColumn("vol_20d", F.stddev("log_return").over(w_vol))
    .dropna(subset=["vol_20d"])
)

df_market_vol = df_vol.groupBy("date").agg(F.avg("vol_20d").alias("market_vol"))
q33, q66 = df_market_vol.approxQuantile("market_vol", [0.33, 0.66], 0.001)

df_market_vol = (
    df_market_vol
    .withColumn(
        "vol_regime",
        F.when(F.col("market_vol") <= F.lit(q33), F.lit("LOW"))
         .when(F.col("market_vol") <= F.lit(q66), F.lit("MEDIUM"))
         .otherwise(F.lit("HIGH"))
    )
)

df_reg = (
    df_vol.join(df_market_vol.select("date", "vol_regime"), on="date", how="inner")
    .select("date", "etf", "log_return", "vol_20d", "vol_regime", "volume")
)

df_reg.write.mode("overwrite").parquet(CP_DF_REG)
df_reg = spark.read.parquet(CP_DF_REG)

etf_counts = df_reg.groupBy("etf").agg(F.count("*").alias("n_obs"))
keep = etf_counts.filter(F.col("n_obs") >= F.lit(MIN_OBS)).select("etf")

df_reg_f = df_reg.join(keep, on="etf", how="inner")

date_counts = df_reg_f.groupBy("date").agg(F.countDistinct("etf").alias("n_etfs"))
stable_dates = date_counts.filter(F.col("n_etfs") >= F.lit(STABLE_THRESHOLD))

START_DATE = stable_dates.orderBy("date").first()["date"]

df_reg_stable = df_reg_f.filter(F.col("date") >= F.lit(START_DATE))

df_reg_stable.write.mode("overwrite").parquet(CP_DF_REG_STABLE)
df_reg_stable = spark.read.parquet(CP_DF_REG_STABLE)

df_r = (
    df_reg_stable
    .select("date", "etf", "log_return", "vol_regime")
    .repartition("date")
)

df_pairs = (
    df_r.alias("a")
    .join(df_r.alias("b"), on="date")
    .where(F.col("a.etf") < F.col("b.etf"))
    .select(
        F.col("date").alias("date"),
        F.col("a.etf").alias("etf_1"),
        F.col("b.etf").alias("etf_2"),
        F.col("a.log_return").alias("ret_1"),
        F.col("b.log_return").alias("ret_2"),
        F.col("a.vol_regime").alias("vol_regime"),
    )
    .repartition("etf_1", "etf_2")
)

w_20 = Window.partitionBy("etf_1", "etf_2").orderBy("date").rowsBetween(-19, 0)

df_corr_20d = (
    df_pairs
    .withColumn("corr_20d", F.corr("ret_1", "ret_2").over(w_20))
    .select("date", "etf_1", "etf_2", "vol_regime","ret_1","ret_2", "corr_20d")
    .dropna(subset=["corr_20d"])
)

df_corr_20d.write.mode("overwrite").parquet(OUT_CORR_20D)

df_corr_20d_p = (
    spark.read.parquet(OUT_CORR_20D)
    .select("vol_regime", "corr_20d")
    .repartition("vol_regime")
)

df_sum_20d = (
    df_corr_20d_p
    .groupBy("vol_regime")
    .agg(
        F.avg("corr_20d").alias("mean_corr"),
        F.expr("percentile_approx(corr_20d, 0.5, 10000)").alias("median_corr"),
        F.stddev("corr_20d").alias("std_corr"),
        F.count("*").alias("n_obs")
    )
)

df_sum_20d.write.mode("overwrite").parquet(OUT_SUM_20D)

spark.read.parquet(OUT_SUM_20D).coalesce(1).write.mode("overwrite").option("header", True).csv(OUT_SUM_20D_CSV)

def write_corr_and_summary(window_size, label, out_corr_path, out_sum_path, out_sum_csv_path):
    w = Window.partitionBy("etf_1", "etf_2").orderBy("date").rowsBetween(-(window_size - 1), 0)
    df_corr = (
        df_pairs
        .withColumn(label, F.corr("ret_1", "ret_2").over(w))
        .select("date", "etf_1", "etf_2", "vol_regime", label)
        .dropna(subset=[label])
    )
    df_corr.write.mode("overwrite").parquet(out_corr_path)

    df_corr_p = (
        spark.read.parquet(out_corr_path)
        .select("vol_regime", label)
        .repartition("vol_regime")
    )

    df_sum = (
        df_corr_p
        .groupBy("vol_regime")
        .agg(
            F.avg(label).alias("mean_corr"),
            F.expr(f"percentile_approx({label}, 0.5, 10000)").alias("median_corr"),
            F.stddev(label).alias("std_corr"),
            F.count("*").alias("n_obs")
        )
    )
    df_sum.write.mode("overwrite").parquet(out_sum_path)
    spark.read.parquet(out_sum_path).coalesce(1).write.mode("overwrite").option("header", True).csv(out_sum_csv_path)

write_corr_and_summary(60, "corr_60d", OUT_CORR_60D, OUT_SUM_60D, OUT_SUM_60D_CSV)
write_corr_and_summary(120, "corr_120d", OUT_CORR_120D, OUT_SUM_120D, OUT_SUM_120D_CSV)

df_corr_60d_p = spark.read.parquet(OUT_CORR_60D).repartition("vol_regime")
daily_60d = df_corr_60d_p.groupBy("date", "vol_regime").agg(F.avg("corr_60d").alias("avg_corr")).orderBy("date")
daily_60d.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT_DAILY_BY_REGIME_60D_CSV)
daily_60d_overall = df_corr_60d_p.groupBy("date").agg(F.avg("corr_60d").alias("avg_corr")).orderBy("date")
daily_60d_overall.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT_DAILY_OVERALL_60D_CSV)

df_corr_120d_p = spark.read.parquet(OUT_CORR_120D).repartition("vol_regime")
daily_120d = df_corr_120d_p.groupBy("date", "vol_regime").agg(F.avg("corr_120d").alias("avg_corr")).orderBy("date")
daily_120d.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT_DAILY_BY_REGIME_120D_CSV)
daily_120d_overall = df_corr_120d_p.groupBy("date").agg(F.avg("corr_120d").alias("avg_corr")).orderBy("date")
daily_120d_overall.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT_DAILY_OVERALL_120D_CSV)

spark.stop()
