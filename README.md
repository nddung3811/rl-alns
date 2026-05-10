# 20252_DCP_RL

Repository cho bai toan lap tuyen thu gom marine debris bang ALNS va cac bien the RL.

## 1. Cau truc chinh

- `main.py`: entrypoint chay thi nghiem.
- `config.py`: cau hinh du lieu, fleet, tham so thuat toan.
- `src/algorithms/`: thuat toan ALNS (classic, adaptive, RL).
- `src/algorithms/rl/`: loi RL (tabular base, online, research).
- `src/operators/`: destroy, repair, scales.
- `src/services/training.py`: trainer RL thong nhat.
- `src/utils/`: data loader, plotting, result writer.
- `datasets/`: du lieu theo split `train/`, `val/`, `test/`.
- `distance/`: distance matrix `.npy` tuong ung tung dataset.
- `results/`: output khi chay.

## 2. Yeu cau moi truong

- Python 3.10+
- Khuyen nghi dung virtual environment.

Vi du (PowerShell):

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install numpy pandas matplotlib
```

Neu dung them PyTorch hoac thu vien khac, cai theo moi truong cua ban.

## 3. Du lieu va split hien tai

Nguon doc du lieu dang dung `datasets/`.

Split mac dinh cho `50_clustered`:

- Train: `04-10`
- Val: `03`
- Test: `01-02`

Luu y: moi file CSV can co distance matrix tuong ung trong `distance/` theo format `distance_matrix_<dataset_key>.npy`.

## 4. Cach chay

### 4.1 Chay mac dinh

```powershell
python main.py
```

Mac dinh dang chay:

- `MAIN_RUN_MODE=sequential`
- `MAIN_RL_PHASE=training`

### 4.2 Chay phase online (val + test mac dinh)

```powershell
$env:MAIN_RL_PHASE='online'
python main.py
```

### 4.3 Smoke test nhanh

```powershell
$env:MAIN_DATASETS='train/50_clustered/marine_debris_50_clustered_outliers_04.csv'
$env:MAIN_ALGORITHMS='ALNS'
$env:MAIN_RUNS='1'
$env:MAIN_RUN_MODE='sequential'
$env:MAIN_RL_PHASE='training'
$env:MAIN_RL_TRAIN_SEEDS='1'
$env:MAIN_RL_EPISODES='1'
$env:MAIN_RL_TRAIN_ITERATIONS='10'
python main.py
```

## 5. Bien moi truong quan trong

- `MAIN_RUN_MODE`: `sequential` hoac `parallel_by_seed`
- `MAIN_RL_PHASE`: `training` hoac `online`
- `MAIN_DATASETS`: danh sach dataset cach nhau boi dau phay
- `MAIN_TRAIN_DATASETS`: override rieng tap train
- `MAIN_ONLINE_DATASETS`: override rieng tap online
- `MAIN_ALGORITHMS`: loc thuat toan theo `name` trong `ALGORITHM_SPECS`
- `MAIN_RUNS`: so run moi thuat toan
- `MAIN_RL_TRAIN_SEEDS`, `MAIN_RL_EPISODES`, `MAIN_RL_TRAIN_ITERATIONS`
- `MAIN_RL_EVAL_SEEDS`, `MAIN_RL_EVAL_ITERATIONS`, `MAIN_RL_EVAL_TAU`

## 6. Ket qua dau ra

Moi lan chay tao thu muc moi trong `results/comparative_runs/`:

- `all_runs.csv`
- `comparison_summary.csv`
- file/plot theo dataset va thuat toan

## 7. Ghi chu van hanh

- Neu loi thieu distance matrix, kiem tra ten file CSV va file `.npy` tuong ung trong `distance/`.
- Voi so iteration rat nho, ket qua co the infeasible, day la hanh vi binh thuong cua smoke test.
- De ket qua on dinh hon, tang `MAIN_RL_TRAIN_ITERATIONS`, `MAIN_RL_TRAIN_SEEDS`, `MAIN_RL_EPISODES`.
