"""Adapter that lets `recallml audit` load, query and retrain a PyTorch model. Copy it and edit the three
functions for your own model:

    recallml audit --adapter torch_adapter.py --model-before before.pt --model-after after.pt ..."""
import torch


def _net(d):
    return torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))


def _tensor(X):
    return torch.tensor(X.to_numpy(dtype="float32"))


def save(model, path):
    torch.save({"d": model[0].in_features, "state": model.state_dict()}, path)


def load_model(path):
    ck = torch.load(path, weights_only=True)
    model = _net(ck["d"])
    model.load_state_dict(ck["state"])
    return model.eval()


@torch.no_grad()
def predict(model, X):
    """P(label = 1) for each row of the feature table."""
    return model(_tensor(X)).squeeze(-1).sigmoid().numpy()


def train(X, y, seed):
    """The training recipe of the deployed model. Used for shadow and noise-floor models."""
    torch.manual_seed(seed)
    model, Xt, yt = _net(X.shape[1]), _tensor(X), torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(150):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(model(Xt).squeeze(-1), yt).backward()
        opt.step()
    return model.eval()
