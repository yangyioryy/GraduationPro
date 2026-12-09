# Remove forced math attention

User reports forced math attention is slow and exhausts GPU memory and explicitly asks to remove it. Desired behavior: use normal PyTorch attention selection, stop on nonfinite loss or gradients before optimizer update, retain separate failure evidence. Remove the option, runtime wrapper, default and checkpoint restoration, and update active instructions. Existing checkpoints should remain loadable; their old backend field must not reactivate math.

Environment: Windows local mssnet PyTorch 2.15.0+cpu; GPU symptoms reported by user, CUDA memory/timing cannot be reproduced here. No server training is authorized or needed for this edit.
