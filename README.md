# K-means-GPU-Optimization
K-means clustering partitions N data points in D dimensions into K clusters by repeating two steps: (1) assign each point to its nearest centroid, and (2) recompute each centroid as the mean of its assigned points. Each iteration costs O(N·K·D), and the assignment step dominates for large datasets. 
