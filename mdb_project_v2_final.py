import time
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.storagelevel import StorageLevel

USER = "s3445240"

PROJECT_ROOT_HDFS = f"hdfs:///user/{USER}/Project_v2"
DATA_DIR = f"{PROJECT_ROOT_HDFS}/data"
RESULTS_DIR = f"{PROJECT_ROOT_HDFS}/results"
CHECKPOINT_DIR = f"{PROJECT_ROOT_HDFS}/checkpoints/spark_cp"

OUT_DAILY_PARQUET = f"{RESULTS_DIR}/daily_prices_parquet"
OUT_RETURNS_1D = f"{RESULTS_DIR}/returns_1d"
OUT_RETURNS_20D = f"{RESULTS_DIR}/returns_20d"
OUT_REGIME_SUMMARY_20D = f"{RESULTS_DIR}/regime_summary_20d"

spark = (
    SparkSession.builder
    .appName("MBD_Project_v2_Final")
    .getOrCreate()
)

sc = spark.sparkContext
sc.setLogLevel("WARN")
sc.setCheckpointDir(CHECKPOINT_DIR)


def safe_parquet_write(df, path, mode="overwrite", n_files=1, max_retries=3, sleep_s=15):
    if n_files and n_files > 0:
        df = df.coalesce(n_files)

    last_err = None
    for attempt in range(max_retries):
        try:
            df.write.mode(mode).parquet(path)
            return
        except Exception as e:
            last_err = e
            time.sleep(sleep_s)
    raise last_err


def eager_checkpoint(df):
    df.persist(StorageLevel.MEMORY_AND_DISK)
    df.count()
    cdf = df.checkpoint(eager=True)
    df.unpersist()
    return cdf


try:
    df_raw = spark.read.parquet(DATA_DIR)
except Exception:
    df_raw = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(DATA_DIR)
    )

df = df_raw
for c in df.columns:
    df = df.withColumnRenamed(c, c.lower())

price_col = None
for c in ["adj_close", "adjclose", "close", "price"]:
    if c in df.columns:
        price_col = c
        break
if price_col is None:
    raise ValueError(f"No price column found: {df.columns}")

if "ticker" not in df.columns:
    if "symbol" in df.columns:
        df = df.withColumnRenamed("symbol", "ticker")
    else:
        raise ValueError(f"No ticker column found: {df.columns}")

df = (
    df.select(
        F.to_date("date").alias("date"),
        F.col("ticker").cast("string"),
        F.col(price_col).cast("double").alias("price"),
    )
    .filter(
        F.col("date").isNotNull()
        & F.col("ticker").isNotNull()
        & F.col("price").isNotNull()
    )
)

df = df.repartition(64, "ticker").persist(StorageLevel.MEMORY_AND_DISK)
safe_parquet_write(df, OUT_DAILY_PARQUET, n_files=64)

w = Window.partitionBy("ticker").orderBy("date")

df_ret = (
    df.withColumn("price_lag1", F.lag("price", 1).over(w))
      .withColumn("ret_1d", (F.col("price") / F.col("price_lag1")) - 1.0)
      .withColumn("price_lag20", F.lag("price", 20).over(w))
      .withColumn("ret_20d", (F.col("price") / F.col("price_lag20")) - 1.0)
      .drop("price_lag1", "price_lag20")
)

df_ret = eager_checkpoint(df_ret)

df_ret_1d = df_ret.select("date", "ticker", "ret_1d").filter(F.col("ret_1d").isNotNull())
df_ret_20d = df_ret.select("date", "ticker", "ret_20d").filter(F.col("ret_20d").isNotNull())

safe_parquet_write(df_ret_1d, OUT_RETURNS_1D, n_files=64)
safe_parquet_write(df_ret_20d, OUT_RETURNS_20D, n_files=64)

q = (
    df_ret_20d.groupBy("date")
    .agg(
        F.expr("percentile_approx(ret_20d, 0.2)").alias("q20"),
        F.expr("percentile_approx(ret_20d, 0.8)").alias("q80"),
    )
)

df_regime = (
    df_ret_20d.join(q, on="date")
    .withColumn(
        "regime",
        F.when(F.col("ret_20d") <= F.col("q20"), "down")
         .when(F.col("ret_20d") >= F.col("q80"), "up")
         .otherwise("mid")
    )
    .drop("q20", "q80")
)

df_regime_stats_20d = (
    df_regime.groupBy("date", "regime")
    .agg(
        F.count("*").alias("n"),
        F.avg("ret_20d").alias("avg_ret_20d"),
        F.stddev("ret_20d").alias("std_ret_20d"),
        F.expr("percentile_approx(ret_20d, 0.5)").alias("median_ret_20d"),
    )
    .orderBy("date", "regime")
)

safe_parquet_write(df_regime_stats_20d, OUT_REGIME_SUMMARY_20D, n_files=4)

df.unpersist()
spark.stop()