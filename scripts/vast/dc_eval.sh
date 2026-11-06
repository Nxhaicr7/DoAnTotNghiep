#!/bin/bash
# Chấm tự động trên DressCode test PAIRED (có ảnh thật làm đáp án): 300 cặp (100/loại, cùng bộ so sánh mục 19), mask chính thức.
# Dùng inference.py + evaluation.py CHÍNH THỨC của DeCo-VTON; cấu hình như service: 512, 10 bước, CFG 2,5.
# Chạy: bash dc_eval.sh orig runs/ft1/final ...   → dc_out/<tag>/metrics.txt (SSIM/LPIPS/FID…)
cd /workspace
PY=venv/bin/python
uv pip install --python $PY -q clean-fid pytorch-fid torchmetrics prettytable lpips "scipy==1.15.3"
mkdir -p dc_gt && for c in upper_body lower_body dresses; do cp -n dc/$c/images/*_0.jpg dc_gt/; done
for ck in "$@"; do
  tag=$([ "$ck" = orig ] && echo orig || basename "$ck")
  if [ "$ck" = orig ]; then M="--hf_repo levinna/DeCo-VTON --hf_subfolder DressCode-512/unet"; else M="--base_model_path $ck"; fi
  [ -d dc_out/$tag/dresscode-512 ] || (cd DeCo-VTON && ../$PY inference.py $M --dataset_name dresscode --data_root_path /workspace/dc --output_dir /workspace/dc_out/$tag \
     --resolution 512 --num_inference_steps 10 --guidance_scale 2.5 --seed 42 --batch_size 16 --eval_pair) > dc_out_$tag.log 2>&1
  for c in upper_body lower_body dresses; do  # inference.py tách thư mục theo loại; SSIM/LPIPS ghép cặp theo tên ảnh (FID n=100 không dùng)
    (cd DeCo-VTON && ../$PY evaluation.py --gt_folder /workspace/dc_gt --pred_folder /workspace/dc_out/$tag/dresscode-512/paired/$c --paired) 2>&1 \
      | grep -E "^\| +[0-9]" | sed "s/^/$c /" >> dc_out/$tag/metrics.txt
  done
  echo "== $tag  (PyTorch-FID | Clean-FID | Clean-KID | PSNR | SSIM | LPIPS)"; cat dc_out/$tag/metrics.txt
done
