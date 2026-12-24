"""MOSI pages optimizer moments to the host. MOSEI retains them on the GPU."""

import torch

NativeAdamW = torch.optim.AdamW


class PagedAdamW(NativeAdamW):
    def load_host_state(self, saved):
        for target, source in zip(self.param_groups, saved["param_groups"], strict=True):
            for param, index in zip(target["params"], source["params"], strict=True):
                if index in saved["state"]:
                    self.state[param] = {
                        k: v.cpu() if torch.is_tensor(v) else v
                        for k, v in saved["state"][index].items()
                    }
            target.update({k: v for k, v in source.items() if k != "params"})

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Expected the existing P0B training loop without a closure")
        original = self.param_groups
        try:
            for group in original:
                buckets, bucket, size = [], [], 0
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if size + p.numel() > 12_000_000 and bucket:
                        buckets.append(bucket)
                        bucket, size = [], 0
                    bucket.append(p)
                    size += p.numel()
                if bucket:
                    buckets.append(bucket)
                for batch in buckets:
                    for p in batch:
                        for key, value in tuple(self.state[p].items()):
                            if key != "step":
                                self.state[p][key] = value.to(p.device)
                    self.param_groups = [dict(group, params=batch)]
                    super().step()
                    for p in batch:
                        for key, value in tuple(self.state[p].items()):
                            if key != "step":
                                self.state[p][key] = value.cpu()
        finally:
            self.param_groups = original


class ResidentAdamW(NativeAdamW):
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Expected the MOSEI training loop without a closure")
        groups = self.param_groups
        try:
            for group in groups:
                bucket, size = [], 0
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    if bucket and size + param.numel() > 12_000_000:
                        self.param_groups = [dict(group, params=bucket)]
                        super().step()
                        bucket, size = [], 0
                    bucket.append(param)
                    size += param.numel()
                if bucket:
                    self.param_groups = [dict(group, params=bucket)]
                    super().step()
        finally:
            self.param_groups = groups
