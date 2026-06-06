# 20252_DCP_RL

Repository cho bai toan lap tuyen thu gom marine debris bang ALNS, tap trung vao
co che lua chon cap toan tu pha huy--tai tao.

## 1. Cau truc chinh

- `main.py`: entrypoint chay thi nghiem.
- `config.py`: cau hinh du lieu, fleet, tham so thuat toan.
- `src/algorithms/`: khung ALNS va ba chinh sach lua chon toan tu.
- `src/algorithms/rl/`: bien the ALNS-Q hoc Q-learning theo trang thai dung trong bao cao.
- `src/operators/`: destroy, repair, scales.
- `src/utils/`: data loader, fitness, initialization, result writer.
- `benchmark_marine_debris/datasets/`: benchmark synthetic dang dung cho thuc nghiem bao cao.
- `benchmark_marine_debris/distance/`: distance matrix `.npy` cua benchmark synthetic.
- `experiments/paper/`: entrypoint PowerShell cho tung thuc nghiem.
- `results/`: output khi chay.

## 2. Yeu cau moi truong

- Python 3.10+
- Khuyen nghi dung virtual environment.

Vi du (PowerShell):

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

## 3. Du lieu va split hien tai

Protocol bao cao dung `benchmark_marine_debris/datasets/` va `benchmark_marine_debris/distance/`. Cac script
trong `experiments/paper/` tu dat hai duong dan nay, vi vay khong can sua
`config.py` truoc moi lan chay.

Split mac dinh cho `50_clustered_outliers`:

- Calibration: `04-10` trong thu muc `train/`
- Val: `03`
- Test: `01-02`

Luu y: moi file CSV can co distance matrix tuong ung trong `benchmark_marine_debris/distance/`
theo format `distance_matrix_<dataset_key>.npy`.

## 4. Cach chay

### 4.1 Chay mac dinh

```powershell
python main.py
```

Mac dinh chay tuan tu `ALNS`, `ALNS-Ada`, va `ALNS-Q`.

### 4.2 Smoke test nhanh

```powershell
$env:MAIN_DATASETS='train/50_clustered_outliers/marine_debris_50_clustered_outliers_04.csv'
$env:MAIN_ALGORITHMS='ALNS'
$env:MAIN_NUM_RUNS='1'
$env:MAIN_ALNS_ITERATIONS='1'
python main.py
```

## 5. Bien moi truong quan trong

- `MAIN_DATASETS`: danh sach bo du lieu can chay
- `MAIN_ALGORITHMS`: loc thuat toan theo `name` trong `ALGORITHM_SPECS`
- `MAIN_NUM_RUNS`: so run moi thuat toan
- `MAIN_WORKERS`: so process doc lap. Gia tri mac dinh `1` la chay tuan tu;
  dat lon hon `1` de chay song song theo seed/run doc lap.
- `MAIN_RUN_DIR`: thu muc run co dinh. Neu dat bien nay, chay lai cung lenh se
  bo qua cac `(dataset, algorithm, run_id)` da co trong `all_runs.csv`.
- `MAIN_ITERATIONS`, `MAIN_ALNS_ITERATIONS`, `MAIN_ALNS_ADA_ITERATIONS`, `MAIN_ALNS_Q_ITERATIONS`
- `MAIN_ALNS_Q_ALPHA`, `MAIN_ALNS_Q_GAMMA`, `MAIN_ALNS_Q_TAU`
- `MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS`: ngan sach thoi gian theo moi diem rac;
  protocol Exp3 dat gia tri `5`.

Sau khi tinh chinh tham so, chi cap nhat ba block `SELECTED_ALNS_COMMON_CONFIG`,
`SELECTED_ALNS_ADA_CONFIG`, va `SELECTED_ALNS_Q_CONFIG` trong `config.py`.
Runner bao cao tu doc cac gia tri nay; khong can sua tung script PowerShell.

Benchmark bao cao va ma tran khoang cach da duoc kem trong repo. Khi can tao
lai bo du lieu theo seed co dinh:

```powershell
python scripts\generate_benchmark.py
```

## 6. Ket qua dau ra

Moi lan chay tao thu muc moi trong `results/comparative_runs/`:

- `all_runs.csv`
- `comparison_summary.csv`
- `cost_history.csv` chi duoc ghi khi bat `MAIN_WRITE_HISTORY=true`; file nay
  chi luu vong dau, vong cuoi va cac lan nghiem tot nhat thay doi. Console
  progress trong PowerShell co the giam bang `MAIN_PROGRESS_LOG_EVERY`.
- `operator_stats.csv` chi duoc ghi khi bat `MAIN_WRITE_OPERATOR_STATS=true`;
  file nay cong don day du tat ca vong lap theo action/state/phase/mode, nen
  dung de phan tich co che chon toan tu.

## 7. Protocol bao cao

Bao cao danh gia ba chinh sach lua chon toan tu trong cung mot khung ALNS:

- `ALNS`: chon ngau nhien deu.
- `ALNS-Ada`: roulette thich nghi theo diem lich su.
- `ALNS-Q`: lua chon co ho tro Q-learning theo trang thai.

Tinh chinh tham so duoc tach thanh ba pha: tham so ALNS dung chung, he so
`rho` cua `ALNS-Ada`, va tham so rieng cua `ALNS-Q`. Mac dinh, moi luot Exp1
chay co dinh `20.000` vong lap de ket qua tuning khong phu thuoc toc do may.

```powershell
.\experiments\paper\run_exp1_common_tuning.ps1
.\experiments\paper\run_exp1_ada_rho_tuning.ps1
.\experiments\paper\run_exp1_q_tuning.ps1
.\experiments\paper\run_exp1_confirm.ps1
```

Exp1 scripts mac dinh dung `-Workers 4` de chay song song theo seed doc lap.
De giu ket qua de resume va tong hop giong cach chay tuan tu, nen dat chung mot
`-RunName`:

```powershell
.\experiments\paper\run_exp1_ada_rho_tuning.ps1 -Workers 4 -RunName server_run
.\experiments\paper\run_exp1_q_tuning.ps1 -Workers 4 -RunName server_run
```

Neu job bi ngat, chay lai dung lenh cu; runner se doc `all_runs.csv` trong
thu muc `server_run` va bo qua cac seed da hoan tat.
Neu can chay tuan tu de doi chieu, truyen them `-Workers 1`.

Thuc nghiem chat luong chay tuan tu tren mot terminal. Voi moi bo du lieu,
runner chay lan luot `ALNS`, `ALNS-Ada`, `ALNS-Q` va cac seed tuong ung truoc
khi chuyen sang bo tiep theo. Ket qua cuoi va log hoi tu dang thua duoc ghi sau
tung run; neu job server bi ngat, chay lai cung lenh se tu dong bo qua cac run
da hoan tat.

```powershell
.\experiments\paper\run_exp3_time_budget_all.ps1
python scripts\summarize_exp3_time_budget.py
```

Tren server Linux co the goi truc tiep:

```bash
python -u scripts/run_exp3_time_budget.py
```

Chi phi tuyet doi chi duoc tong hop trong cung mot bo du lieu con. Khi tong hop
nhieu bo, su dung do lech tuong doi va thu hang theo tung instance.
Khong dung sparse `cost_history.csv` de ket luan tan suat chon toan tu. Phan
tich hanh vi toan tu doc `operator_stats.csv`, trong do so lieu da duoc cong
don tu day du cac vong lap cua tung run.

## 8. Ghi chu van hanh

- Neu loi thieu distance matrix, kiem tra ten file CSV va file `.npy` tuong ung trong `benchmark_marine_debris/distance/`.
- Voi so iteration rat nho, ket qua co the infeasible, day la hanh vi binh thuong cua smoke test.
- De ket qua on dinh hon, tang ngan sach thoi gian hoac so vong lap.
- Protocol chay day du va lenh Exp4 nam trong `experiments/paper/README.md`.



