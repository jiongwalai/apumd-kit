# APUMD training example

Run these commands from this directory with a source build of DeePMD-kit
and the matching PyTorch operators installed. Use a fresh working copy for
each run because the trainer writes checkpoints and files under `apumd/`.

```bash
dp --pt train-apumd train_cnn_v1.json
ls -l apumd/{config.npy,weight.npy,map.npy,model.pb}
```

This four-step example uses the Ge/Te data under `../nvnmd/data`. It checks
the export path. A model trained for four steps is unsuitable for simulation.
The resulting `model.pb` is a device package. Use a software model or a
training checkpoint for further work in PyTorch.

The two v0 files preserve the original APUMD CNN and QNN inputs with paths
relative to this directory. They are long-running legacy templates for the
original workflow. The upstream NVNMD inputs remain under `../nvnmd/train`.
