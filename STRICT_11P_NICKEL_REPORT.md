# Strict 11-Personnel vs 4-2-5 Nickel No-Blitz Verification Study (`N = 1,602`)

## 1. Objective & Strict Controlled Filtering
To eliminate all personnel, package, and blitz confounding and rigorously test **(A) Methodological & Tactical Validity** and **(B) Novel Tactical Discoveries**, the NFL Big Data Bowl tracking dataset was filtered to an exact homogeneous matchup:

1. **Base Developing Pass Situation**: `SHOTGUN` + `TRADITIONAL` dropback, Open Field (`yardline > 20`), clean plays (no sacks/penalties/spikes), excluding quick-short passes (`TTT <= 2.2s` & `passLength <= 5 yd`).
2. **No-Blitz Constraint**: `numberOfPassRushers <= 4` (7 coverage defenders in space on every snap).
3. **Exact Personnel Lock (0% Package Variance)**:
   - **Offense**: `11 Personnel` (`1 RB, 1 TE, 3 WR` + `1 QB`) = **100%**
   - **Defense**: `Nickel 4-2-5` (`4 DL, 2 LB, 5 DB`) = **100%**

Resulting homogeneous population: **`N = 1,602` plays** (`270` Defensive Breakdowns = `16.85%`, `475` 0-yard Incomplete passes).

---

## 2. Proof of Validity (結果の妥当性)

### 2.1 Canonical `(y, x)` Slot Assignment Matches True NFL Positions
Sorting snap coordinates from Offense Right (`-y`) to Offense Left (`+y`) maps directly onto real NFL tactical roles (`outputs/strict_11p_nickel/slot_position_validity.json`):
- **Node 1 (`QB`)**: `100.0%` QB
- **Nodes 2 & 6 (`Off_1` RightOut / `Off_5` LeftOut)**: `91.3%` & `92.4%` outside WR (remainder split-out TE)
- **Nodes 7 & 13 (`Def_1` RightOut / `Def_7` LeftOut)**: `97.8%` & `96.3%` outside CB
- **Nodes 8 & 12 (`Def_2` / `Def_6` Overhang)**: `82.5%`–`82.8%` Nickel Slot CB + Safeties (`FS/SS`)
- **Node 10 (`Def_4` Middle Hook)**: `70.8%` Inside Linebackers (`MLB/ILB/OLB`)
- **Node 4 (`Off_3` Middle)**: `80.3%` RB (`42.6%`) + TE (`37.7%`); **Nodes 3 & 5**: Slot WR (`44.2%`–`52.4%`) + TE/RB.

### 2.2 Out-of-Sample 5-Fold Generalization & Geometric Shortcut Removal
Dedicated 120-epoch Semantic SA-TDGFormer models trained solely on `N = 1,602`:

| Setting (`N = 1,602`) | Raw `(x,y,s)` + TULCA (Unseen 2D Fisher / ROC-AUC) | Rule Tactical + TULCA (Unseen 2D Fisher / ROC-AUC) | **Proposed Semantic AI + TULCA (Unseen 2D Fisher / ROC-AUC)** | Noise ROC-AUC (±3yd shift + ±1yd jitter) |
| :--- | :---: | :---: | :---: | :---: |
| **Full 14 (`snap -> arrived`)** | `0.1056` / `0.6734` | `0.1087` / `0.7032` | **`0.1567` (1.48x)** / **`0.7040`** | Raw `0.5062` vs **AI `0.7040`** |
| **No-Ball 13 (Players Only)** | `0.0545` / `0.6210` | `0.0832` / `0.6334` | **`0.1419` (2.60x)** / **`0.6495`** | Raw `0.5177` vs **AI `0.6487`** |
| **Pre-Throw 14 (`snap -> throw`)** | `0.0063` / `0.5282` | `0.0734` / `0.5798` | **`0.0913` (14.5x)** / **`0.6010`** | Raw `0.5112` vs **AI `0.6012`** |
| **Inside 9 (QB + 3 Slot/TE/RB + 5 Ni/LB/S)** | `0.0718` / `0.5944` | `0.0723` / `0.6195` | **`0.1125` (1.57x)** / **`0.6442`** | Raw `0.4876` vs **AI `0.6448`** |
| **Outside 5 (QB + 2 Out WR + 2 Out CB)** | `0.0686` / `0.6015` | `0.0329` / `0.5957` | **`0.0843` (1.23x)** / **`0.6285`** | Raw `0.5262` vs **AI `0.6261`** |

- In **Pre-Throw 14**, where ball flight and receiver convergence do not exist yet, Raw `(x,y,s)` + TULCA collapses (`Fisher = 0.0063`, `ROC = 0.5282`), while Semantic AI + TULCA achieves **14.5x Unseen Fisher separation (`0.0913`)** and aligns strongly with true coverage mechanics (`spatial_pressure r = +0.862`, `nearest_opp_cushion r = -0.724`, `pass_lane_occlusion r = +0.720`).

### 2.3 Ground-Truth Verification on 0-Yard Incomplete Passes ("Hidden Breakdowns")
All `N = 475` incomplete passes carry `0` gained yards and label `y = 0` (`Non-Breakdown`). Evaluating strict Out-of-Fold (unseen test fold) AI+TULCA probabilities on these `y = 0` plays proves the model captures **true tactical coverage breakdown rather than yardage memorization**:
- **Top 20% AI-Risk Incompletes (`mean prob = 0.792`) vs Bottom 20% (`mean prob = 0.211`)**:
  - **Mid-to-Late Coverage Pressure Collapse**: `-0.1800` vs `+0.0431` ($p = 1.35 \times 10^{-13}$)
  - **Pass Corridor Engagement / Occlusion**: `0.5329` vs `0.3311` ($p = 1.81 \times 10^{-17}$)
- **Play-by-Play Ground Truth**: High-scoring incomplete plays correspond to genuine **uncaught deep coverage busts** (receivers `7.3–7.9 yd` wide open downfield, saved only by QB overthrow or pass-rush hit), e.g., `2018110406 / 3815` (`WAS vs ATL`, `7.91 yd` open at `26.2` air yards, OOF AI Risk `0.834`) and `2018090903 / 1235` (`TEN vs MIA`, `7.44 yd` open at `20.4` air yards, OOF AI Risk `0.799`).

---

## 3. Novel Discoveries Under Zero Personnel & Blitz Variance (新たな発見)

1. **Pure Coaching Scheme Differences Persist While Raw TULCA Loses All Team Signal**:
   - Even with **0% personnel variance (`11p vs 4-2-5 Nickel`) and 0% blitz variance**:
     - **Play Outcomes remain team-invariant**: Defense Breakdown Rate $\eta^2 = 1.4\%$ (n.s.), EPA Allowed $\eta^2 = 0.9\%$ (n.s.), Offense Breakdown Rate $\eta^2 = 1.5\%$ (n.s.).
     - **Offensive Formation Width (`off_spacing_early_yd`) becomes even stronger**: $\eta^2 = 15.2\%$ ($p < 10^{-40}$). Proposed Semantic Contrastive-1 captures significant offensive team individuality ($\eta^2 = 4.0\%, p < 10^{-3}$), whereas Raw `(x,y,s)` TULCA-1 drops to **non-significant ($\eta^2 = 2.3\%$, n.s.)**.
     - **Defensive Coverage Geometry inside identical 4-2-5 Nickel diverges sharply by team**: Early Cushion $\eta^2 = 6.9\%$ ($p < 10^{-4}$), Spatial Pressure $\eta^2 = 6.8\%$ ($p < 10^{-4}$). **Proposed Semantic Contrastive-1 retains $\eta^2 = 6.7\%$ ($p < 10^{-4}$)**, while **Raw `(x,y,s)` TULCA-1 completely collapses to $\eta^2 = 1.2\%$ (n.s.)**.
2. **Separating Press-Man vs Soft-Zone Philosophy Inside Identical 4-2-5 Nickel (`N = 250`)**:
   - Without retraining the SSL encoder, applying TULCA to distinguish Press-Man teams (`NE, DEN, KC`) from Soft-Zone teams (`IND, LAC, PHI`) inside pure `11p vs 4-2-5 Nickel` No-Blitz achieves **Unseen 5-Fold ROC-AUC `0.7850` (2D Fisher `0.6795`)** vs Raw `(x,y,s)` + TULCA **ROC-AUC `0.6170` (2D Fisher `0.1967` — 3.45x improvement)**.
3. **Inside Slot/Seam (`Inside 9`) Dominates Outside 1-on-1 (`Outside 5`) in Pure 11p-vs-Nickel**:
   - Even when outside WRs (`91–92% WR`) and outside CBs (`96–98% CB`) are cleanly isolated, `Inside 9` (`Fisher = 0.1125`, driven by `pass_lane_occlusion r = +0.634`) carries **1.33x stronger unseen breakdown separability** than `Outside 5` (`Fisher = 0.0843`, driven by `spatial_pressure r = +0.512` and `closing_speed r = -0.423`).
