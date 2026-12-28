"""Run TotalSegmentator's lung_nodules network directly through nnU-Net with smaller tiles, so it fits in 8 GB on CPU.
The network is fully convolutional; only the sliding-window tile size changes (published: 128x192x192).
Usage: python3 -I nod_small.py IN.nii.gz OUT.nii.gz [patch_z patch_y patch_x]"""
import os, sys, time, glob
os.environ.update(nnUNet_def_n_proc='1', nnUNet_n_proc_DA='0', OMP_NUM_THREADS='2')
import torch, numpy as np, nibabel as nib
torch.set_num_threads(2)

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

src, dst = sys.argv[1], sys.argv[2]; patch = [int(x) for x in sys.argv[3:6]] or [64, 128, 128]
fold = glob.glob(os.path.expanduser('~/.totalsegmentator/nnunet/results/Dataset913_lung_nodules/*3d_fullres'))[0]
p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=False,
                    device=torch.device('cpu'), verbose=False, allow_tqdm=False)
p.initialize_from_trained_model_folder(fold, use_folds=(0,), checkpoint_name='checkpoint_final.pth')
p.configuration_manager.configuration['patch_size'] = patch
t = time.time()
base = dst.replace('.nii.gz', '')
p.predict_from_files_sequential([[src]], [base], save_probabilities=False, overwrite=True)
print('nodules done', round(time.time() - t), 's', 'patch', patch, flush=True)
