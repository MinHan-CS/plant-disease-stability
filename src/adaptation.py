"""Single-round reference implementation for cached frozen CLIP features."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import scipy.linalg
from sklearn.cluster import KMeans

OPT_SEED = 2027


def representatives(features, k=16, *, plantdoc=False):
    """One class, candidates sorted by ID. Returns row positions, not centroids."""
    if plantdoc:
        x = F.normalize(torch.as_tensor(np.asarray(features), dtype=torch.float32)).numpy()
    else:
        x = np.asarray(features, dtype=np.float64)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    km = KMeans(n_clusters=k, random_state=2027, n_init=10, algorithm="lloyd").fit(x)
    ids = []
    for j in range(k):
        group = np.flatnonzero(km.labels_ == j)
        if not len(group):
            raise ValueError("Not enough distinct features to fill clusters")
        ids.append(group[np.argmin(np.linalg.norm(x[group]-km.cluster_centers_[j],axis=1))])
    return np.asarray(ids)


def linear_probe(initial, views, y, scale):
    """ZS-LP with cached views. The epoch budget is based on original images."""
    w = torch.nn.Parameter(initial.clone())
    opt = torch.optim.SGD([w], lr=.1, momentum=.9)
    rng = np.random.RandomState(OPT_SEED)
    x = views.transpose(0,1).reshape(-1, views.shape[-1])
    target = y.repeat(views.shape[1])
    steps = len(y)//256
    if not steps:
        raise ValueError('This protocol needs at least 256 support images.')
    for epoch in range(300):
        opt.param_groups[0]['lr'] = 1e-5 if epoch==0 else .05*(1+math.cos(math.pi*(epoch-1)/300))
        for batch in rng.rand(len(x)).argsort()[:steps*256].reshape(steps,256):
            logits = (F.normalize(x[batch]) @ F.normalize(w).T)*scale
            opt.zero_grad()
            F.cross_entropy(logits,target[batch]).backward()
            opt.step()
    return F.normalize(w.detach())


def rescore(z, crop, g):
    """Inputs are logits. Output scores are used for ranking only."""
    log_r = crop.log_softmax(1)[:,g]
    marginal = torch.stack([z[:,g==j].logsumexp(1) for j in range(crop.size(1))],1)
    log_q = marginal.log_softmax(1)[:,g]
    return {'raw':z, 'HiE':z+log_r, 'HiE05':z+.5*log_r, 'crop':z+.5*(log_r-log_q)}


def predict(views, y, text, query, g, log_scale):
    """Raw float32 views [16C,20,D], class texts [C,D], query features [N,D]."""
    assert views.shape == (16*len(text),20,text.shape[1])
    assert torch.all(torch.bincount(y,minlength=len(text))==16)
    assert len(g)==len(text) and torch.bincount(g).min()>0
    scale = torch.tensor(float(log_scale), dtype=torch.float32).exp()
    q = F.normalize(query)
    coarse = torch.stack([text[g==i].mean(0) for i in range(int(g.max())+1)])
    crop = (q @ linear_probe(coarse,views,g[y],scale).T)*scale
    zs = (q @ linear_probe(text,views,y,scale).T)*scale
    txt = F.normalize(text)
    lp = lp_plus(F.normalize(F.normalize(views,dim=2).mean(1)),y,txt,q)
    keys = F.normalize(views.mean(1)).numpy()
    affinity = np.exp(45*(q.numpy() @ keys.T-1.).astype(float))
    votes = affinity[:,np.argsort(y.numpy(),kind='stable')].T.reshape(len(text),16,len(q)).sum(1).T
    tip = torch.from_numpy((100.*q.numpy()) @ txt.numpy().T+1024*votes)
    return {model+'_'+rule: scores.argmax(1).numpy() for model,z in
            [('zs',zs),('lp',lp),('tip',tip)] for rule,scores in rescore(z,crop,g).items()}


def lp_plus(x, y, text, query):
    # CPU float32 translation of LinearProbe_P2, using its fixed final iterate.
    # Every row is one distinct original; input vectors are unit length.
    n, d = x.shape
    classes = text.shape[0]
    assert n == 16 * classes
    text_scores = x @ text.T
    groups = F.one_hot(y, classes).to(x.dtype)
    init = groups.T @ x
    # For a balanced support set, the mean of the classwise correct text scores
    # is precisely the authors' scalar final_init_alpha_mean divided by 250.
    self_scores = (groups * text_scores / groups.sum(dim=0)).sum(dim=0)
    alpha0 = (250.0 * self_scores.double()).mean()
    alpha = (torch.ones((1, classes)) * alpha0).requires_grad_()
    top_eigen = scipy.linalg.eigh((x.T @ x).numpy(), eigvals_only=True)[-1]
    lr_w = float(4 * n / top_eigen)
    lr_alpha = n / (4 * text_scores.square().sum(dim=0).max())
    torch.manual_seed(OPT_SEED)
    head = torch.nn.Linear(d, classes, bias=True)
    with torch.no_grad():
        head.weight.copy_(init)
    optimizer = torch.optim.SGD(head.parameters(), lr=lr_w, momentum=.9)
    for epoch in range(300):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(x) + alpha * text_scores, y)
        loss.backward()
        optimizer.step()
        # Upstream zero_grad applies only to classifier.parameters(). Its alpha
        # gradient accumulates across iterations, including after each update.
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                alpha.sub_(lr_alpha * alpha.grad)
    with torch.no_grad():
        logits = head(query) + alpha * (query @ text.T)
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        return logits
