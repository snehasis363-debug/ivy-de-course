# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # S03 Lab: how Spark works
# MAGIC Fill in every `____`. Run cells one by one with Shift + Enter and watch for the **See performance** link under each cell.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.functions import spark_partition_id
RAW = "/Volumes/workspace/default/raw"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part A. Lazy evaluation
# MAGIC This cell only builds a plan. Note how long it takes.

# COMMAND ----------

orders = spark.read.csv(f"{RAW}/orders.csv", header=True, inferSchema=True)
stores = spark.read.csv(f"{RAW}/stores.csv", header=True, inferSchema=True)
delivered = orders.filter("order_status = 'DELIVERED'")
by_city = (delivered.join(stores, "store_id")
             .groupBy("city").agg(F.sum("order_amount").alias("revenue")))

# COMMAND ----------

# The action: expected 7
by_city.count()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B. Read the plan (bottom up). Find: Exchange, the join type, the Filter.

# COMMAND ----------

by_city.explain("formatted")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part C. Run it, then click See performance > the statement > See query profile

# COMMAND ----------

display(by_city)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part D. Partitions

# COMMAND ----------

display(orders.groupBy(spark_partition_id().alias("partition")).count())

# COMMAND ----------

by4 = orders.repartition(4)
display(by4.groupBy(spark_partition_id().alias("partition")).count())

# COMMAND ----------

by_store = orders.repartition(4, "store_id")
display(by_store.groupBy(spark_partition_id().alias("partition")).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part E. Your explanation
# MAGIC Replace this text with 5 to 8 sentences explaining the `display(by_city)` job stage by stage: action, stage 1, shuffle, stage 2, rows crossing the shuffle.

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC The display(by_city) action triggers a Spark job to calculate city-wise revenue.
# MAGIC
# MAGIC In Stage 1, Spark reads orders.csv, applies the DELIVERED filter, and joins the filtered orders with the small stores table using a Broadcast Hash Join.
# MAGIC
# MAGIC Spark then performs a partial aggregation by city, calculating intermediate revenue totals within the partitions.
# MAGIC
# MAGIC Next, Spark performs a shuffle (Exchange) using hashpartitioning(city), so that records belonging to the same city can be processed together.
# MAGIC
# MAGIC In Stage 2, Spark performs the final aggregation by merging the partial revenue totals for each city.
# MAGIC
# MAGIC According to the S03 learner guide, only 7 partially aggregated rows cross the shuffle in this example, rather than all the delivered order records.
# MAGIC
# MAGIC Finally, Spark returns 7 rows containing the cities and their total revenue.
# MAGIC

# COMMAND ----------

