# PointWorld inference

Follow the [setup and inference command](../README.md#run). Set
`--save-prediction` to save the predicted point motion alongside the timing JSON.
For timing comparisons, use the same checkpoint and batch in both profiles.
The default runner performs five warmups and twenty timed forwards with the
model and batch already on the device.
