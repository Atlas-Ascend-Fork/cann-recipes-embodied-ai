# Copyright (c) 2026 LeeSeunghun
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Released PointWorld metrics with shared selections and one scalar transfer.

PointWorld optimization: reduce host waits without removing a metric. Retain
torch.quantile and population standard deviation. Empty selections report NaN
statistics, including batches without supervised points.
"""

import torch


def confidence_statistics(args, log_var, valid, indices, var_floor, var_ceiling):
    if not indices.numel():
        values = dict.fromkeys(
            (
                "uncertainty/mean",
                "confidence/mean",
                "confidence/std",
                "confidence/max",
                "confidence/min",
            ),
            float("nan"),
        )
        return values, torch.zeros_like(valid)

    var = log_var.exp().reshape(valid.numel(), -1)
    scalar_var = var.mean(-1) if var.shape[-1] > 1 else var.squeeze(-1)
    confidence = (1.0 - (scalar_var - var_floor) / max(1e-12, var_ceiling - var_floor)).clamp(0, 1)
    valid_var = var.index_select(0, indices)
    valid_conf = confidence.index_select(0, indices)
    values = {
        "uncertainty/mean": valid_var.mean(),
        "confidence/mean": valid_conf.mean(),
        "confidence/std": valid_conf.std(unbiased=False),
        "confidence/max": valid_conf.max(),
        "confidence/min": valid_conf.min(),
    }
    keep = min(max(float(args.confidence_thres), 0.0), 1.0)
    threshold = torch.quantile(valid_conf, q=max(0.0, 1.0 - keep))
    return values, (confidence >= threshold).view_as(valid)


@torch.no_grad()
def collect(
    args,
    per_point_loss,
    weights,
    moved_mask,
    static_mask,
    valid,
    l2,
    log_var,
    pred_norm,
    variance_bounds,
):
    if pred_norm is None:
        raise ValueError("pred_norm is required by the released metric contract")
    values = {}
    masks = {"all": valid, "moved": moved_mask & valid, "static": static_mask & valid}
    indices = {
        key: torch.nonzero(mask.flatten(), as_tuple=False).flatten() for key, mask in masks.items()
    }

    def stat(tensor, selection, name, extrema=False):
        if indices[selection].numel():
            selected = tensor.reshape(valid.numel(), -1).index_select(0, indices[selection])
            values[name + "/mean"] = selected.mean()
            if extrema:
                values[name + "/max"] = selected.max()
                values[name + "/min"] = selected.min()
        else:
            values[name + "/mean"] = float("nan")
            if extrema:
                values[name + "/max"] = float("nan")
                values[name + "/min"] = float("nan")

    loss = (per_point_loss * weights).sum()
    values.update(dynamics_loss=loss, total_loss=loss)
    for key in ("moved", "static", "all"):
        stat(l2, key, "l2" + ("" if key == "all" else "_" + key))
    for key in ("all", "moved", "static"):
        stat(pred_norm, key, "pred" + ("" if key == "all" else "_" + key), True)
    confidence_values, confident = confidence_statistics(
        args, log_var, valid, indices["all"], *variance_bounds
    )
    values.update(confidence_values)
    for key in ("moved", "static", "all"):
        selection = key + "_conf"
        indices[selection] = torch.nonzero(
            (masks[key] & confident).flatten(), as_tuple=False
        ).flatten()
        stat(l2, selection, "l2" + ("" if key == "all" else "_" + key) + "_conf")
    values["weights/mean"] = weights.mean()
    values["weights/sum"] = weights.sum()
    keys = [key for key, value in values.items() if torch.is_tensor(value)]
    host_values = torch.stack([values[key] for key in keys]).detach().cpu().tolist()
    values.update(zip(keys, host_values))
    count = indices["all"].numel()
    values["moved_percentage"] = indices["moved"].numel() / count if count else float("nan")
    values["static_percentage"] = indices["static"].numel() / count if count else float("nan")
    values["supervised_percentage"] = count / l2.numel() if l2.numel() else float("nan")
    return values


def reuse_single_domain(args, domains, metric_keys, log_dict):
    """Reuse metrics only when a domain selects exactly the complete batch."""
    if not domains or len(set(domains)) != 1:
        return None
    result = dict(log_dict)
    for domain in args.domains:
        result.update(
            {
                f"{domain}/{key}": log_dict[key] if domain == domains[0] else float("nan")
                for key in metric_keys
            }
        )
    return result
