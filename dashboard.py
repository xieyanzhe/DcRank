import argparse
import json
import os
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

from dataset import Dataset
from evaluator import evaluate, cal_return_ratios
from model import select_model
from models.config import get_market_hyperparams
from seed import set_seeds


class MetricStore:
    def __init__(self, max_points=3000):
        self.max_points = max_points
        self.lock = threading.Lock()
        self.series = defaultdict(lambda: deque(maxlen=max_points))
        self.latest = {}
        self.start_time = time.time()

    def add(self, step, metrics):
        with self.lock:
            for key, value in metrics.items():
                if isinstance(value, (float, int, np.floating, np.integer)):
                    v = float(value)
                    if np.isfinite(v):
                        self.series[key].append((int(step), v))
                        self.latest[key] = v

    def snapshot(self):
        with self.lock:
            payload = {
                "uptime_sec": time.time() - self.start_time,
                "latest": dict(self.latest),
                "series": {k: [{"x": x, "y": y} for x, y in list(v)] for k, v in self.series.items()}
            }
        return payload


def tensor_stat(t):
    return {
        "mean": float(t.mean().detach().cpu()),
        "std": float(t.std(unbiased=False).detach().cpu()),
        "min": float(t.min().detach().cpu()),
        "max": float(t.max().detach().cpu()),
    }


class DashboardTrainer:
    def __init__(self, model, optimizer, lr_scheduler, data_feature, train_dataloader, eval_dataloader, test_dataloader, device, store):
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.data_feature = data_feature
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        self.scaler = data_feature["scaler"]
        self.market_name = str(data_feature.get("market_name", "")).lower()
        self.device = device
        self.store = store
        self.global_step = 0
        self.best_score = float("-inf")
        self.best_valid_perf = None
        self.best_test_perf = None
        self.best_weights = self._snapshot_weights()
        self.val_step = 1

    def _snapshot_weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def selection_score(self, perf):
        return perf["total"]

    def cal_train_loss_with_metrics(self, data):
        market_cfg = get_market_hyperparams(self.market_name)
        pred, aux = self.model.forward(data)
        pred = self.scaler.inverse_transform(pred).squeeze(-1)
        truth = self.scaler.inverse_transform(data["y"])
        x_inv = self.scaler.inverse_transform(data["x"])
        mask = data["mask"].min(dim=1)[0].unsqueeze(1)
        mask = mask / (torch.mean(mask) + 1e-6)
        huber_loss = F.huber_loss(pred, truth, reduction="none")
        huber_loss = torch.mean(huber_loss * mask)

        rank_losses = []
        causal_losses = []
        treatment_losses = []
        pred_ratio_all = []
        truth_ratio_all = []
        pw_pred_all = []
        pw_truth_all = []
        factual_ratio_all = []
        ret0_all = []
        ret1_all = []
        treatment_all = []
        propensity_all = []
        last_price_all = x_inv[:, -1, :, -1]
        all_propensities = aux["propensity"]
        for i in range(pred.shape[0]):
            cur_mask = mask[i].view(-1).bool()
            cur_pred = pred[i].view(-1, 1)[cur_mask]
            cur_truth = truth[i].view(-1, 1)[cur_mask]
            last_price = last_price_all[i].view(-1, 1)[cur_mask]
            pred_ratio = (cur_pred - last_price) / (last_price.abs() + 1e-6)
            truth_ratio = (cur_truth - last_price) / (last_price.abs() + 1e-6)
            pw_pred = pred_ratio - pred_ratio.transpose(0, 1)
            pw_truth = truth_ratio - truth_ratio.transpose(0, 1)
            sign_truth = torch.sign(pw_truth)
            valid_pairs = sign_truth != 0
            if valid_pairs.any():
                rank_losses.append(F.softplus(-sign_truth[valid_pairs] * pw_pred[valid_pairs]).mean())

            ret0_i = aux["ret0"][i].reshape(self.model.node_num, self.model.output_time, self.model.output_dim).permute(1, 0, 2).squeeze(-1)
            ret1_i = aux["ret1"][i].reshape(self.model.node_num, self.model.output_time, self.model.output_dim).permute(1, 0, 2).squeeze(-1)
            ret0_i = ret0_i.view(-1, 1)[cur_mask]
            ret1_i = ret1_i.view(-1, 1)[cur_mask]

            threshold = market_cfg["treatment_threshold"]
            market_avg = torch.mean(truth_ratio, dim=0, keepdim=True)
            residual = truth_ratio - market_avg
            res_std = torch.std(residual) + 1e-6
            res_norm = residual / res_std
            treatment = torch.where(
                res_norm > threshold,
                torch.ones_like(res_norm),
                torch.where(
                    res_norm < -threshold,
                    torch.zeros_like(res_norm),
                    torch.full_like(res_norm, 0.5)
                )
            )

            prop_i = all_propensities[i][cur_mask]
            factual_price = last_price * (1 + treatment * ret1_i + (1 - treatment) * ret0_i)
            factual_ratio = (factual_price - last_price) / (last_price.abs() + 1e-6)

            valid_mask = (treatment != threshold)
            if valid_mask.any():
                valid_prop = prop_i[valid_mask]
                valid_treat = treatment[valid_mask]
                treatment_losses.append(F.binary_cross_entropy(valid_prop.clamp(1e-6, 1-1e-6), valid_treat, reduction='mean'))
                valid_factual = factual_ratio[valid_mask]
                valid_truth = truth_ratio[valid_mask]
                causal_losses.append(F.huber_loss(valid_factual, valid_truth, reduction='mean'))

            pred_ratio_all.append(pred_ratio.detach())
            truth_ratio_all.append(truth_ratio.detach())
            pw_pred_all.append(pw_pred.detach().reshape(-1, 1))
            pw_truth_all.append(pw_truth.detach().reshape(-1, 1))
            factual_ratio_all.append(factual_ratio.detach())
            ret0_all.append(ret0_i.detach())
            ret1_all.append(ret1_i.detach())
            treatment_all.append(treatment.detach())
            propensity_all.append(prop_i.detach())

        rank_loss = torch.stack(rank_losses).mean() if rank_losses else pred.new_tensor(0.0)
        causal_loss = torch.stack(causal_losses).mean() if causal_losses else pred.new_tensor(0.0)
        treatment_loss = torch.stack(treatment_losses).mean() if treatment_losses else pred.new_tensor(0.0)
        conf_expand = aux["confounder"].expand(-1, self.model.node_num, -1)
        orth_loss = ((aux["deconf"] * conf_expand).sum(dim=-1).pow(2)).mean()
        total_loss = (
            huber_loss
            + market_cfg["rank_w"] * rank_loss
            + market_cfg["causal_w"] * causal_loss
            + market_cfg["treatment_w"] * treatment_loss
            + market_cfg["orth_w"] * orth_loss
        )

        pred_ratio_cat = torch.cat(pred_ratio_all, dim=0)
        truth_ratio_cat = torch.cat(truth_ratio_all, dim=0)
        pw_pred_cat = torch.cat(pw_pred_all, dim=0)
        pw_truth_cat = torch.cat(pw_truth_all, dim=0)
        factual_ratio_cat = torch.cat(factual_ratio_all, dim=0)
        ret0_cat = torch.cat(ret0_all, dim=0)
        ret1_cat = torch.cat(ret1_all, dim=0)
        treatment_cat = torch.cat(treatment_all, dim=0)
        propensity_cat = torch.cat(propensity_all, dim=0)
        confounder_norm = aux["confounder"].detach().norm(dim=-1).mean()
        deconf_norm = aux["deconf"].detach().norm(dim=-1).mean()

        metrics = {
            "train/total_loss": float(total_loss.detach().cpu()),
            "train/huber_loss": float(huber_loss.detach().cpu()),
            "train/rank_loss": float(rank_loss.detach().cpu()),
            "train/causal_loss": float(causal_loss.detach().cpu()),
            "train/treatment_loss": float(treatment_loss.detach().cpu()),
            "train/orth_loss": float(orth_loss.detach().cpu()),
            "train/pred_ratio_mean": tensor_stat(pred_ratio_cat)["mean"],
            "train/pred_ratio_std": tensor_stat(pred_ratio_cat)["std"],
            "train/truth_ratio_mean": tensor_stat(truth_ratio_cat)["mean"],
            "train/truth_ratio_std": tensor_stat(truth_ratio_cat)["std"],
            "train/pw_pred_mean": tensor_stat(pw_pred_cat)["mean"],
            "train/pw_pred_std": tensor_stat(pw_pred_cat)["std"],
            "train/pw_truth_mean": tensor_stat(pw_truth_cat)["mean"],
            "train/pw_truth_std": tensor_stat(pw_truth_cat)["std"],
            "train/factual_ratio_mean": tensor_stat(factual_ratio_cat)["mean"],
            "train/factual_ratio_std": tensor_stat(factual_ratio_cat)["std"],
            "train/ret0_mean": tensor_stat(ret0_cat)["mean"],
            "train/ret1_mean": tensor_stat(ret1_cat)["mean"],
            "train/treatment_mean": tensor_stat(treatment_cat)["mean"],
            "train/propensity_mean": tensor_stat(propensity_cat)["mean"],
            "train/propensity_std": tensor_stat(propensity_cat)["std"],
            "train/propensity_min": tensor_stat(propensity_cat)["min"],
            "train/propensity_max": tensor_stat(propensity_cat)["max"],
            "train/confounder_norm": float(confounder_norm.detach().cpu()),
            "train/deconf_norm": float(deconf_norm.detach().cpu()),
            "train/rank_w": market_cfg["rank_w"],
            "train/causal_w": market_cfg["causal_w"],
            "train/treatment_w": market_cfg["treatment_w"],
            "train/orth_w": market_cfg["orth_w"],
        }
        return total_loss, metrics

    def train(self, epochs):
        for epoch in range(epochs):
            print(f"\nEpoch {epoch} training..., lr: {self.optimizer.param_groups[0]['lr']}")
            for data in self.train_dataloader:
                self.model.train()
                self.global_step += 1
                data.to_tensor(self.device)
                self.optimizer.zero_grad()
                loss, metrics = self.cal_train_loss_with_metrics(data)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.lr_scheduler.step()
                metrics["train/lr"] = float(self.optimizer.param_groups[0]["lr"])
                self.store.add(self.global_step, metrics)
                if self.global_step % self.val_step == 0:
                    self.validate(self.eval_dataloader, if_record=True)

    @torch.no_grad()
    def validate(self, data_loader, if_record=False):
        self.model.eval()
        masks = []
        pred_ratios = []
        true_ratios = []
        for data in data_loader:
            data.to_tensor(self.device)
            pred = self.model.predict(data)
            pred = self.scaler.inverse_transform(pred)
            data["x"] = self.scaler.inverse_transform(data["x"])
            data["y"] = self.scaler.inverse_transform(data["y"])
            data["mask"] = data["mask"].min(dim=1)[0].unsqueeze(1)
            masks.append(data["mask"].cpu().numpy())
            last_price = data["x"][:, -1, :, -1]
            data["mask"] = data["mask"].min(dim=1)[0].unsqueeze(1)
            pred_ratio, true_ratio = cal_return_ratios(pred, data["y"], last_price)
            pred_ratios.append(pred_ratio.cpu().numpy())
            true_ratios.append(true_ratio.cpu().numpy())
        masks = np.concatenate(masks, axis=0).squeeze().transpose(1, 0)
        pred_ratios = np.concatenate(pred_ratios, axis=0).squeeze().transpose(1, 0)
        true_ratios = np.concatenate(true_ratios, axis=0).squeeze().transpose(1, 0)
        perf = evaluate(pred_ratios, true_ratios, masks)
        cur_select_score = self.selection_score(perf)
        eval_metrics = {f"eval/{k}": float(v) for k, v in perf.items()}
        eval_metrics["eval/selection_score"] = float(cur_select_score)
        self.store.add(self.global_step, eval_metrics)
        if cur_select_score > self.best_score and if_record:
            self.best_score = cur_select_score
            self.best_valid_perf = perf
            self.best_test_perf = perf
            self.best_weights = self._snapshot_weights()
        elif not if_record:
            self.best_score = cur_select_score
            self.best_valid_perf = perf
            self.best_test_perf = perf
        return perf["total"]

    def test(self):
        self.model.load_state_dict(self.best_weights)
        _ = self.validate(self.test_dataloader, if_record=False)
        print(f"Best performance: {self.best_test_perf}")

    def save_best_weights(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        payload = {
            "model_state_dict": self.best_weights,
            "best_test_perf": self.best_test_perf,
            "market_name": self.market_name,
        }
        torch.save(payload, save_path)
        print(f"Best weights saved to: {save_path}")


def build_dashboard_html():
    html_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<html><body><h3>dashboard.html not found</h3></body></html>"


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ["/", "/index.html"]:
                content = build_dashboard_html().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            if self.path == "/data":
                content = json.dumps(store.snapshot(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            return
    return Handler


def start_server(host, port, store):
    server = ThreadingHTTPServer((host, port), make_handler(store))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market_name", type=str, default="Nikkei")
    parser.add_argument("--model_name", type=str, default="DcRank")
    parser.add_argument("--input_window", type=int, default=16)
    parser.add_argument("--output_window", type=int, default=1)
    parser.add_argument("--output_dim", type=int, default=1)
    parser.add_argument("--scaler_type", type=str, default="none")
    parser.add_argument("--train_subset_ratio", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=0.0005)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dashboard_host", type=str, default="0.0.0.0")
    parser.add_argument("--dashboard_port", type=int, default=8765)
    parser.add_argument("--save_best_weight_path", type=str, default="")
    args = parser.parse_args()

    set_seeds(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.market_name == "Nikkei":
        args.batch_size = 64
    else:
        args.batch_size = 16

    store = MetricStore(max_points=5000)
    server = start_server(args.dashboard_host, args.dashboard_port, store)
    print(f"Dashboard: http://{args.dashboard_host}:{args.dashboard_port}/")

    dataset = Dataset(args)
    train_dataloader, eval_dataloader, test_dataloader = dataset.get_data()
    data_feature = dataset.get_data_feature()
    model = select_model(args.model_name, args, data_feature, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    trainer = DashboardTrainer(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        data_feature=data_feature,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        test_dataloader=test_dataloader,
        device=device,
        store=store
    )
    trainer.train(epochs=args.epochs)
    trainer.test()
    if args.save_best_weight_path:
        trainer.save_best_weights(args.save_best_weight_path)
    server.shutdown()
