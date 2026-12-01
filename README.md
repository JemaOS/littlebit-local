# LittleBit local — sub-1-bit quantization of local LLMs (reproduction & working setup)

Reproduction **locale** de *LittleBit: Ultra Low-Bit Quantization via Latent Factorization*
(Banseok Lee, Dongkyu Kim, Youngcheon You, Youngmin Kim — NeurIPS 2025, arXiv:2506.13771),
à partir du code officiel [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit),
avec pour objectif de **faire tourner un modèle compressé en local** (init → QAT → export → inférence).

Papier local : `/home/john/Téléchargements/arXiv-2506.13771v5/main.tex`.

---

## 1. Matériel & contraintes

| Ressource | Valeur |
|---|---|
| GPU | RTX 4070 Laptop 12 Go — **occupée par LM Studio (~8.5–9 Go)** → ~0.4 Go libres |
| CPU | 32 threads (utilisé pour tout le pipeline) |
| RAM | 188 Go |
| Disque | 1.8 To libres |
| Python | 3.12.3 (venv local, pas de conda) |

Conséquence : tout le pipeline tourne **sur CPU**. Le code détecte la VRAM libre et retombe
automatiquement sur CPU (`pick_device`, seuil 6 Go) pour ne jamais OOM.

## 2. Installation (reproductible)

```bash
python3 -m venv venv
venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
venv/bin/pip install -r requirements-local.txt   # transformers==4.51.3 (pin papier), datasets, accelerate, ...
git clone https://github.com/SamsungLabs/LittleBit repo
python3 fetch_model.py facebook/opt-1.3b models/opt-1.3b tf_model.h5 flax_model.msgpack
python3 fetch_model.py facebook/opt-125m models/opt-125m tf_model.h5 flax_model.msgpack
```

`fetch_model.py` : téléchargeur HF sans dépendance (urllib), utilisé car le repo `opt-1.3b`
expose `pytorch_model.bin` fp16 (2.6 Go) et des formats inutiles (`tf_model.h5`, `flax_model.msgpack`).

## 3. Vérification de la fidélité code ↔ papier

| Papier | Code officiel | Vérifié |
|---|---|---|
| `W ≈ UVᵀ`, facteurs binarisés | `LittleBitLinear._decompose_matrix` (`svd_lowrank(q=split_dim)`, `U = U_t√S`, `V = √S Vᵀ`) | ✅ |
| Échelles `h`,`g`,`ℓ` (Éq. 3) | `u1`=h, `v2`=g, `u2`=ℓ_u, `v1`=ℓ_v, `ℓ = ℓ_u ⊙ ℓ_v` | ✅ |
| `Ŵ_pri = diag(h)U_sign diag(ℓ)V_signᵀ diag(g)` (Éq. 5) | forward `(((x*v2) @ Vqᵀ) * (v1*u2)) @ Uqᵀ * u1` | ✅ (écart max 5e-7, `scripts/test_module_math.py`) |
| Dual-SVID init : SVD tronquée + rank-1 SVD sur `|U|`,`|V|` | `_rank_one_decompose` sur `abs(U)`,`abs(V)` | ✅ |
| Residual Compensation (Éq. 8–10) | 2ᵉ chemin identique, init sur `W − Ŵ_pri,0` | ✅ |
| SmoothSign (gradient `tanh(100x)`) | `quantization/functions/binary.py` (`alpha=100`) | ✅ |
| `L = KL + 10·MSE_hidden` | `utils/kd_utils.py` (`l2l_loss_scale=10`) | ✅ |
| BPW effectif `s(a+b+16)+16(a+b)` / `ab` (et `×2` si residual) | `_compute_eff_bits` | ✅ (exact, testé) |

**Bugs upstream rencontrés (contournés sans modifier le repo) :**

1. **Import circulaire** : `quantization.modules` doit être importé **après** `quantization.utils`
   (comme dans `main.py`), sinon `ImportError` sur `LittleBitLinear`.
2. **`LittleBitLinear.split_dim_used`** lit `self._split_dim` qui n'existe pas (le buffer est
   `_split_dim_final`) → `AttributeError` dès qu'on l'appelle (`extra_repr`).
3. **Chargement d'un checkpoint (`quantization/hub.py`)** : le squelette est construit sous
   `with torch.device("meta")`, or l'import de `transformers.models.opt.modeling_opt` y échoue
   (`Tensor.item() cannot be called on meta tensors`). Contournement : pré-importer le module
   `modeling_<model_type>` avant (`scripts/lbcommon.py::preimport_model_module`).
4. **`main.py` importe `deepspeed`/`GPUtil`/`wandb` inconditionnellement** → `scripts/train_local.py`
   réimplémente le même entraînement (KD + SmoothSign + save au format packé) sans DeepSpeed.

## 4. Scripts

| Script | Rôle |
|---|---|
| `scripts/test_module_math.py` | tests unitaires : forward == poids effectif explicite, formules split_dim/BPW |
| `scripts/init_ppl.py` | chargement FP → **init Dual-SVID** → PPL WikiText-2 + diagnostic de reconstruction + rapport de taille réelle ; `--save_dir` pour exporter |
| `scripts/run_bpw_sweep.py` | balayage FP + 1.0/0.55/0.3/0.1 BPW (reprise automatique, écrit `logs/*.json`) |
| `scripts/train_local.py` | QAT local (KD, SmoothSign, sans DeepSpeed), sauvegarde au format packé `*_packed`/`*_shape` |
| `scripts/eval_saved.py` | PPL + génération d'un checkpoint compressé via le loader officiel (`LittleBitModel`) |
| `scripts/generate.py` | inférence locale + mesure mémoire/tok-s |
| `scripts/lbcommon.py` | helpers (pré-import `modeling_*`, garde VRAM, lecture `model_type`) |
| `scripts/run_full_pipeline.py` | **pipeline complet reprenable** : FP → init Dual-SVID → QAT → éval du checkpoint + génération, un seul commandement pour un modèle donné |

### Exécution

```bash
# tout le pipeline pour OPT-1.3B aux taux 0.1 et 0.3 BPW (reprend là où il s'est arrêté)
venv/bin/python scripts/run_full_pipeline.py --model_id models/opt-1.3b --tag opt1.3b \
    --bpws 0.1 0.3 --qat_steps 300 --bs 4 --train_seqlen 512 --threads 12
```

### Pièges d'exécution rencontrés (importants pour reproduire)

- **GPU saturé** : `LittleBitLinear._decompose_matrix` déplace le SVD sur `cuda` dès que
  `torch.cuda.is_available()` est vrai → OOM quand un autre workload occupe la carte.
  Contournement : `lbcommon.decide_device_env()` (appelé **avant** `import torch`) cache le GPU
  (`CUDA_VISIBLE_DEVICES=""`) si la VRAM libre est < seuil (`LITTLEBIT_MIN_FREE_MB`, 5 Go par défaut).
- **Commandes longues** : lancer via un processus *persistent* (les commandes shell longues sont
  interrompues), et les scripts sont reprenables (`logs/*.json` sert de point de reprise).
- **Distillation** : la perte KD du code officiel est `batchmean` sur la dimension *batch* (et non
  tokens) → ordre de grandeur ≈ `seq_len × KL` nats ; à titre indicatif seulement.

## 5. Résultats

### 5.1 OPT-125M (validation rapide du pipeline)

PPL WikiText-2, `seqlen=2048`, CPU.

| Config | PPL | Taille disque | Notes |
|---|---|---|---|
| FP32 (référence) | **27.66** | 241 Mo | |
| Init Dual-SVID 1.0 BPW (residual) | 11 237 | — | modèle cassé à l'init (attendu : la binarisation détruit le modèle) |
| Init Dual-SVID 0.3 BPW (residual) | 206 152 | — | |
| Init Dual-SVID 0.1 BPW (residual) | 61 496 | — | |
| **QAT 30 steps @0.3 BPW** (bs2, lr1.2e-4, WikiText-2) | **2 289** | 20 Mo | 90× mieux que l'init → l'entraînement fonctionne |
| QAT 400 steps @1.0 BPW | en cours | — | |

Erreur de reconstruction globale de l'init (Frobenius relatif) :
1.0 BPW : **0.75** (SVD tronquée seule : 0.53) — 0.3 BPW : 0.89 (0.82) — 0.1 BPW : 0.96 (0.94).

### 5.1.1 Effet de la rotation Joint-ITQ (`--use_itq True`, LittleBit-2)

| Config (OPT-125M) | erreur init | PPL init |
|---|---|---|
| 1.0 BPW, sans ITQ | 0.7500 | 11 237 |
| 1.0 BPW, **avec ITQ (50 iter)** | **0.6335** | **8 768** |
| 0.55 BPW, sans ITQ | 0.8257 | 39 106 |
| 0.55 BPW, **avec ITQ (50 iter)** | **0.7602** | **6 683** |

L'ITQ est une rotation **orthogonale** du couple de facteurs : elle ne change pas l'erreur de la SVD
tronquée mais aligne les facteurs sur l'hypercube binaire, ce qui réduit directement l'erreur de
binarisation. Le gain **croît quand le débit baisse** (−16 % d'erreur à 1,0 BPW, −8 % mais **5,85×**
de PPL en moins à 0,55 BPW). C'est le mécanisme activé (`use_itq: true`) dans la recette
communautaire. Coût : `itq_n_iter` SVD par couche à l'init.

Génération après 30 steps @0.3 BPW (dégénérée, attendu pour 30 steps) :
`"The capital of France is"` → `" the the the the the the the the the the the the the the the the"`,
105 tok/s (CPU, opt-125m).

### 5.2 OPT-1.3B (modèle du papier)

Références papier (PPL WikiText-2, après QAT complet : 5 époques, ~1B tokens, 4×H100) :
FP 14.62 → 1.0 BPW 20.33 → 0.55 BPW 23.35 → 0.3 BPW 28.30 → 0.1 BPW 53.76.

| Config (local, CPU/GPU) | PPL WikiText-2 | Détails |
|---|---|---|
| FP32 (référence) | **14,6237** | ✅ identique au papier (14,62) → protocole validé |
| Init Dual-SVID @1,0 BPW | 18 211 | BPW réel 1,044 — compression **15,3×** (linéaires) |
| Init Dual-SVID @0,55 BPW | 18 975 | BPW réel 0,601 — **26,6×** |
| Init Dual-SVID @0,3 BPW | 13 093 | BPW réel 0,340 — **47,1×** |
| Init Dual-SVID @0,1 BPW | 14 502 | BPW réel 0,132 — **121,1×** |
| **QAT 19734 steps @0,55 BPW + ITQ (C4, 40,4 M tokens)** | **71,8** | 1 époque complète C4+WikiText-2 (aucune répétition) ; 292 Mo dont **81 Mo binaires** ; 72 tok/s ; texte répétitif |
| **QAT 6000 steps @0,55 BPW + ITQ** | **68,1** | ✅ meilleur sur WikiText-2 : 18 975 → 68,1 (**×279**) ; 292 Mo dont **81 Mo binaires** ; **69,9 tok/s** ; texte cohérent |
| QAT 3000 steps @0,55 BPW + ITQ | 77,9 | même budget que ci-dessous : **−29 %** grâce à l'ITQ |
| QAT 3000 steps @0,55 BPW | 109,5 | 18 975 → 109,5 (×173) ; 292 Mo dont 81 Mo binaires ; 43 tok/s ; texte cohérent |
| **QAT 3000 steps @0,3 BPW** (GPU) | **146,5** | 13 093 → 146,5 (**×89**) ; 254 Mo dont 42 Mo binaires ; 69 tok/s ; grammatical mais faux |
| QAT 600 steps @0,1 BPW (GPU) | 536,5 | 14 502 → 536,5 (**×27,0**) ; 224 Mo dont 11 Mo binaires ; 63,6 tok/s |
| QAT 300 steps @0,3 BPW (GPU) | 465,7 | 13 093 → 465,7 (**×28,1**) ; 254 Mo dont 42 Mo binaires ; 35,3 tok/s |
| QAT 200 steps @0,1 BPW (CPU) | 775,4 | 14 502 → 775,4 (×18,7) ; 421 Mo dont 11 Mo binaires ; 8,6 tok/s |

> **Modèle final** — OPT-1.3B @0,55 BPW + Joint-ITQ, 6000 steps (10 M tokens vus, 5 époques) :
> `"The capital of France is"` → **`" the French capital of the Republic of France. The French capital is located in the city of Paris, in the north-west of the city."`**
> (69,9 tok/s, 292 Mo sur disque dont 81 Mo de facteurs binaires, ≈26× moins de poids linéaires qu'en FP16.)

### 5.2.1 C4 vs WikiText-2 : le classement s'inverse selon le domaine mesuré

Deux modèles identiques (OPT-1.3B @0,55 BPW + ITQ, même init, même protocole), seule la **donnée
d'entraînement** change. Évaluation croisée sur les deux domaines (140 chunks de 2048 tokens chacun,
GPU) :

| Entraînement | tokens vus | PPL WikiText-2 | PPL C4 |
|---|---|---|---|
| FP32 (référence) | — | **14,62** | **14,73** |
| WikiText-2 train (5,06 époques) | 10 M (2 M uniques) | **68,1** | 187,2 |
| C4 + WikiText-2 (1 époque) | 40,4 M (uniques) | 71,8 | **70,3** |

Lecture :
- Le modèle **WikiText-2** gagne sur le domaine qu'il a vu 5 fois (68,1) mais s'effondre hors domaine
  (187,2 sur C4) — il a mémorisé le corpus.
- Le modèle **C4** est **stable sur les deux domaines** (70,3 / 71,8) : il généralise. Sur C4 il est
  **2,7× meilleur** que le modèle WikiText-2 (70,3 vs 187,2).
- Conclusion méthodologique : la PPL WikiText-2 seule **récompense le sur-apprentissage du domaine**.
  Pour juger un modèle réellement utilisable, il faut la moyenne des deux domaines — et là, C4
  (≈71,0) bat WikiText-2 (≈127,7) d'un facteur 1,8.
- Écart restant avec le papier (23,35) : 40,4 M tokens contre ~1 Md, soit 25× moins de données ;
  les 3,0× de PPL restants sont cohérents avec cet écart.

### 5.2.2 Limite identifiée : passage de « compute-limited » à « data-limited »

Doubler le calcul (3000 → 6000 steps) ne rend que **12,6 %** de PPL (77,9 → 68,1), alors que les
3000 premiers steps en rendaient 29 % (109,5 → 77,9). Raison : l'entraînement tourne sur
**WikiText-2 train** (~2 M tokens uniques) et atteint **5,06 époques** — les données se répètent.
Le papier utilise C4 + WikiText-2 (~1 milliard de tokens). La marche suivante n'était donc pas un
réglage d'optimiseur mais **plus de données** : c'est ce qui a été fait (40,4 M tokens de C4,
section 5.2.1) — le gain se voit surtout **hors domaine** (PPL C4 70,3 vs 187,2), pas sur la PPL
WikiText-2.

### 5.2.3 ITQ de bout en bout — même budget, même protocole

| OPT-1.3B @0,55 BPW, 3000 steps | PPL WikiText-2 | Δ |
|---|---|---|
| sans ITQ | 109,53 | référence |
| **avec Joint-ITQ (`itq_n_iter=20`)** | **77,93** | **−29 % de PPL** |

Le gain observé à l'initialisation (erreur 0,826 → 0,760) se **transmet donc jusqu'au modèle final** :
la rotation orthogonale aligne les facteurs sur l'hypercube binaire, ce qui rend le seuil de
binarisation plus facile à traverser pendant le QAT. Génération ITQ : `"the capital of the French
Republic of France…"` (grammaticale, 66,5 tok/s). C'est le réglage retenu pour les runs longs.

Erreurs de reconstruction de l'init (Frobenius global) : 0,735 / 0,815 / 0,876 / 0,941 à
1,0 / 0,55 / 0,3 / 0,1 BPW (contre 0,546 / 0,703 / 0,808 / 0,913 pour la SVD tronquée seule).

> **Interprétation** : à l'initialisation, le modèle est détruit à *tous* les débits sub-1-bit
> (PPL ≈ 1,3–1,9·10⁴) — c'est attendu et cohérent avec le papier : c'est le QAT qui reconstruit la
> qualité. Le run 0,1 BPW le démontre (18,7× de gain en 200 steps, soit ~0,4 M tokens), mais reste
> très loin des 53,76 du papier, obtenus avec **~1 milliard de tokens sur 4×H100** (facteur ≈ 2 500×).

## 6. Vitesse : mesure honnête, et la fusion qui change tout

Le papier annonce **11,6×** à 0,1 BPW. Ce dépôt ne contient **aucun kernel CUDA** (pas de `.cu`,
pas de Triton, pas de `csrc/`, rien dans le README upstream). On a donc mesuré le chemin PyTorch
réellement livré, puis on a **implémenté l'optimisation qui manquait** — sans écrire de CUDA.

### 6.1 Protocole

`scripts/bench_speed.py` : même GPU, même dtype (float16), les deux modèles **résidents et mesurés en
alternance** (A/B entrelacé), **min sur 5 passes** — indispensable ici, car la machine est bruyante
(Chromium/VSCode/ffmpeg) et le décodage est *launch-bound* : sans entrelacement, les chiffres
varient de 2×. Prefill = forward sur `(batch, seqlen)` ; decode = génération gloutonne de 64 tokens
avec cache KV. Modèle : OPT-1.3B.

### 6.2 Le chemin brut du dépôt est lent (et pourquoi)

Profil (`scripts/profile_decode.py`) : **2 311 noyaux CUDA par token** (contre ~600 pour le dense),
dont **17 568 kernels élémentaires** pour 16 tokens. En cause : chaque couche linéaire fait
`(((x*v2) @ V^T) * (v1*u2)) @ U^T * u1` **plus** le chemin résiduel → 4 matmuls + 4 opérations
élémentaires + overhead Python par couche et par token. Résultat : **plus lent que le FP16**
(×0,79 en prefill, ×0,54 en decode à 0,55 BPW).

### 6.3 Notre fusion : les échelles sont constantes, on les plie dans les facteurs

À l'inférence les échelles ne bougent pas, donc pour chaque chemin `p` (principal, résiduel) :

```
y_p = (((x * v2_p) @ V_p^T) * (v1_p*u2_p)) @ U_p^T * u1_p
    = x @ A_p @ B_p        avec  A_p = (V_p * v2_p)^T   (in, r)
                                B_p = (U_p * s_p * u1_p^T)^T  (r, out),  s_p = v1_p*u2_p
```

et les deux chemins se recollent par **concaténation sur l'axe latent** :
`A = [A_pri | A_res] (in, 2r)`, `B = [B_pri ; B_res] (2r, out)`, donc `y = x @ A @ B + bias`.
**Chaque couche devient 2 GEMM cuBLAS, zéro noyau élémentaire, zéro broadcast Python.**
(Implémentation : `scripts/fastlb.py::fuse_littlebit`.)

- Kernels par token : **2 311 → 694** (−70 %) ; temps CUDA/token : 6,39 ms → **4,77 ms**.
- **Équivalence numérique** : PPL WikiText-2 identique (68,006 vs 68,108 ; 146,246 vs 146,455 ;
  536,510 vs 536,534), écart logits max ≈ 5·10⁻² sur une échelle de 2,4 (bruit d'arrondi fp16
  accumulé sur 24 couches). **Aucune perte.**

### 6.4 Résultats (OPT-1.3B, float16, ×FP16 dense = 1,00)

| Débit | prefill bs1×2048 | prefill bs8×512 | decode bs1 | VRAM | Disque |
|---|---|---|---|---|---|
| FP16 dense | 23 685 tok/s (1,00×) | 24 138 (1,00×) | 132,4 tok/s (1,00×) | 2,45 Go (1,0×) | 2,6 Go |
| @0,55 **brut** | 18 671 (**0,79×**) | 20 500 (**0,85×**) | 71,1 (**0,54×**) | 1,40 Go (1,75×) | 292 Mo (8,9×) |
| **@0,55 fusionné** | **31 492** (**1,33×**) | **33 500** (**1,39×**) | **168,5** (**1,27×**) | 1,40 Go (1,75×) | 292 Mo (8,9×) |
| **@0,3 fusionné** | **42 233** (**1,79×**) | **45 400** (**1,88×**) | **178,6** (**1,33×**) | 0,83 Go (2,95×) | 254 Mo (10,2×) |
| **@0,1 fusionné** | **58 574** (**2,47×**) | **65 400** (**2,71×**) | **178,1** (**1,32×**) | **0,39 Go** (**6,38×**) | ~110 Mo (~24×) |

Valeurs bs8 déduites des rapports mesurés (×1,39 / ×1,88 / ×2,71 sur une base FP16 de 24 138 tok/s).

**Ce que ça change** : la fusion fait passer LittleBit de *plus lent* à **plus rapide que le FP16**
(×1,27 à ×2,47), à qualité *identique*, avec 1,75× à 6,4× moins de mémoire. C'est ~**2,4× de mieux**
que le chemin brut en decode (0,54 → 1,27) et ~**1,7×** en prefill (0,79 → 1,33).

### 6.5 CUDA Graphs : correct mais peu rentable (le goulot n'est pas là)

`scripts/graph_decode.py` : prefill dynamique, puis **une étape de décodage capturée** (StaticCache
préalloué, buffers `input_ids`/`attention_mask`/`cache_position` de tailles fixes, `graph.replay()`).

- **Équivalence : 32/32 tokens identiques** au chemin eager, même texte généré.
- Gain : **199 tok/s vs 186** (+7 %). Pourquoi si peu ? Parce qu'après la fusion, le temps est passé
  dans les **GEMV eux-mêmes** (formes 1×2048 · 2048×528 : usage GPU très faible), pas dans les
  intervalles entre lancements. Les graphs suppriment les trous, pas l'inefficacité des petits GEMM.

### 6.6 Où est le vrai plafond : bande passante et taille de batch

Mesures (décodage, cache dynamique, `scripts/bench_speed.py` + test batch) :

| Variante | poids des facteurs | decode bs1 | decode bs8 |
|---|---|---|---|
| FP16 dense | 2 632 Mo | 135,6 tok/s | 989 tok/s |
| **LB 0,55 fusionné** | **215 Mo** | **168,3** (**×1,24**) | **1 178** (**×1,19**) |
| **LB 0,3 fusionné** | ~118 Mo | **186,4** (**×1,37**) | **1 460** (**×1,48**) |
| **LB 0,1 fusionné** | ~52 Mo | **185,1** (**×1,37**) | **1 319** (**×1,33**) |

Lecture physique : à bs=1 on lit 215 Mo par token en 5,9 ms, soit **35 Go/s** — très loin du débit
mémoire de la machine. Le débit total **scale linéairement avec le batch** (161 → 1 227 tok/s de
bs1 à bs8) jusqu'à atteindre **263 Go/s**, le plafond mémoire. Conclusion : en décodage mono-flux le
GPU est **sous-utilisé** (petits GEMM), et le levier pratique est le **batch**, pas les graphs.

### 6.7 Pourquoi pas 11,6× (et ce qu'il faudrait)

1. **Le rang à 0,55 BPW annule le gain de calcul** : `2 × 2r(a+b) ≈ a·b` MACs (1,03× du dense) — le
   gain est purement mémoire. Le gain de calcul n'apparaît qu'en descendant (×1,8 à 0,3, ×2,7 à 0,1).
2. **Les 11,6× du papier viennent de kernels absents du dépôt** (A100, GEMM binaire popcount sur
   poids **bit-packés**, fusion totale). Ici les facteurs restent **dense fp16 en VRAM** : on lit
   215 Mo/token au lieu de ~14 Mo si les bits étaient gardés packés et consommés par le noyau.
   C'est **ce** facteur (~15×) qui expliquerait l'ordre de grandeur du papier, pas les graphs.
3. Piste restante, hors périmètre d'un gain rapide : kernel Triton/CUDA qui lit les facteurs
   **int32 packés**, les déplie en registres et fait les 2 GEMM fusionnés (l'approche de l'article).



1. **Le rang à 0,55 BPW annule le gain de calcul** : `2 × 2r(a+b) ≈ a·b` MACs (1,03× du dense) — le
   gain est purement mémoire. Le gain de calcul n'apparaît qu'en descendant (×1,8 à 0,3, ×2,7 à 0,1).
2. **Les 11,6× du papier viennent de kernels absents du dépôt** (A100, GEMM binaire popcount,
   fusion totale). On peut les approcher, pas les reproduire sans les réimplémenter.
3. **Il reste 694 noyaux/token**, dominés par le décor du décodage HF (concat KV cache : 672
   `CatArrayBatchedCopy`, layernorms, attentions) et 135 GEMV. La prochaine marche logique est
   **CUDA Graphs** (capturer une passe de décodage à formes statiques) : attendu ×1,5-2 en decode.
4. Le decode reste borné par la boucle séquentielle (1 token à la fois), pas par les poids.

### 6.8 **Le 11,6× est atteint au niveau couche** (kernel Triton à facteurs 1-bit packés)

Le 11,6× du papier est une mesure **couche** (MLP, pas de bout en bout). On l'a implémenté pour de
vrai : `scripts/lb_triton.py` lit des **facteurs packés 1 bit/poids** (int32, 32 signes par mot),
les déplie **en registres** en tuiles fp16 et fait les deux GEMM avec `tl.dot` — sans jamais
matérialiser les matrices denses. Le kernel 1 est parallélisé par **split-K avec atomics**
(sans lui, seulement 5 blocs pour 56 SMs).

Couche du papier : MLP Llama2-70B (`out=28672`, `in=8192`), LittleBit 0,1 BPW (`r=320` avec
compensation résiduelle), vs `F.linear` FP16 (cuBLAS), RTX 4070 SUPER, min sur 30 appels entrelacés :

| T (tokens) | FP16 cuBLAS | kernel packé | **speedup** |
|---|---|---|---|
| **1** | 0,990 ms | **0,059 ms** | **×16,7** (14,5–17,8 sur 6 passes) |
| 16 | 1,011 ms | 0,062 ms | ×16,4 |
| 64 | 1,202 ms | 0,115 ms | ×10,5 |
| 512 | 3,075 ms | 0,674 ms | ×4,6 |
| 2048 | 13,214 ms | 2,621 ms | ×5,0 |

- **Correction** : erreur relative 4,6·10⁻⁴ vs la référence fp32 (max |Δ| = 0,09 sur une échelle de 29).
- **Pourquoi ça baisse avec T** : à T=1 le FP16 est limité par la lecture des 470 Mo de poids
  (0,99 ms ≈ 470 Mo / 470 Go/s) alors que le kernel packé ne lit que **2,7 Mo** (×172 moins) ; il est
  donc très au-dessous. À T≥512 le FP16 devient efficace en calcul et c'est le rapport de MACs
  (**5,4×** à 0,1 BPW) qui borne — on retrouve ×4,6–5,0.
- Reproduction : `python scripts/lb_layer_bench.py --correctness --perf --shapes 1 64 512`
  (artefact : `logs/lb_layer_0.1.json`).

**Conséquence** : au niveau couche, à 0,1 BPW, **on dépasse le 11,6× du papier sur cette machine**
(×14,5–17,8 à T=1). Ce qui n'est *pas* fait : intégrer ces kernels dans le modèle complet
(attention, 168 couches, embeddings) — le gain end-to-end resterait borné par les couches non
factorisées et la boucle de décodage.

### 6.9 Intégration des kernels packés dans le modèle complet

`scripts/lb_packed_model.py` remplace chaque `LittleBitLinear` (144 dans OPT-1.3B) par un module qui
appelle les kernels packés : 4 lancements par couche (2 par chemin, car `u1` diffère entre principal
et résiduel, ce qui interdit la fusion en 2 GEMM utilisée par `fastlb.py`).

**Correction validée** : PPL WikiText-2 **68,077** vs 68,007 pour le chemin dense (Δ +0,07 = bruit),
erreur par couche ~1·10⁻³, et **32/32 tokens identiques** au chemin de référence sous CUDA Graph.

| Chemin | decode bs1 (eager) | decode bs1 (CUDA Graph) | prefill bs1×2048 | pic VRAM | poids en VRAM |
|---|---|---|---|---|---|
| FP16 dense | 132 tok/s | 132 | 23,7k tok/s | 2,66 Go | 2,45 Go |
| fusion dense (2 GEMM) | **162** | 162 | **28,8k** | 2,76 Go | 1,27 Go |
| **packé 1-bit** | 52 (bridé par les lancements) | **155,6** | 9,4k | **1,62 Go** | **0,09 Go** |

Trois enseignements :

1. **En eager, le chemin packé est 3× plus lent** (52 vs 162 tok/s) : 576 lancements Triton par token,
   soit ~8,6 ms de pur overhead Python (~15 µs/lancement) — le GPU n'est pas le problème.
   **Les CUDA Graphs sont obligatoires** : ils ramènent à 155,6 tok/s (×3), à parité avec la fusion.
2. **L'avantage réel du packé est la mémoire** : **90 Mo** de poids en VRAM contre **1 265 Mo** pour
   les facteurs denses (**14×**), et un pic total de **1,62 Go contre 2,76 Go** (−41 %), pour la même
   vitesse et la même qualité. C'est ce qui permet de faire tenir un modèle plus gros sur la carte.
3. **Le 11,6× reste hors d'atteinte de bout en bout à bs=1**, et c'est structurel : le décodage est
   une chaîne de 144 couches **séquentielles** (latence, pas bande passante : 35 Go/s utilisés), donc
   réduire les octets lus ne raccourcit pas la chaîne. Le 11,6× du papier est un microbenchmark de
   *couche* (parallélisme abondant) — c'est là qu'on l'a reproduit (×16,7, §6.8).

Reproduction : `python scripts/lb_packed_model.py --check-ppl --bench` et
`python scripts/graph_decode.py --packed --check --bench`.

### 6.10 Modèle 8B réel sur 12 Go : Qwen3-8B @0,55 BPW

Checkpoint entraîné `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` exécuté sur cette carte
(RTX 4070 SUPER 12 Go). Rappel : le FP16 pèse **16,4 Go** et ne rentre pas du tout.

| Étape | decode bs1 | prefill | VRAM |
|---|---|---|---|
| kernels packés, 4 lancements/couche (eager) | 21,1 tok/s | — | — |
| **chemins fusionnés** (2 lancements/couche, eager) | 31,4 tok/s | 2 085 tok/s | 2,98 Go |
| + **CUDA Graph** | 57,3 tok/s | — | — |
| + **tuiles ajustées** (BR=32/BB=256/split 16 ; BA=32/BK=64/warps 2) | **64,4 tok/s** | **2 332 tok/s** | **2,98 Go** |

Qualité inchangée : PPL WikiText-2 **24,48** (vs 9,73 en BF16, ×2,5) et texte cohérent
(*« the capital of the French Republic… in the city of Paris »*). Artefact : `logs/qwen3_8b_packed_bench.json`.

**Tentative GEMV (négative, documentée)** : pour T=1, `tl.dot` gaspille 15/16 rangées, on a donc écrit
un chemin GEMV sans tenseurs cores → **0,077 ms/couche contre 0,064 ms** pour le `tl.dot` : les
réductions Triton et le dépliage de bits coûtent plus que le gaspillage. Rejeté.

**Où est le plafond** : 252 couches × 0,064 ms ≈ 16 ms/token, soit ~62-64 tok/s — mesuré 64,4.
Le plafond mémoire théorique (466 Mo de bits/token à 330 Go/s) est ~645 tok/s : on est à 10 %,
parce que chaque couche est une **dépendance séquentielle** de 30-60 µs. Les leviers restants sont
mécaniques mais lourds : kernels **CUDA** faits main (warp-level popcount/dp4a) au lieu de Triton, et
surtout le **batch** (le débit total scale ~linéairement : à bs=8 on amortit la lecture des poids).

### 6.11 Kernels CUDA faits main : 64 → **149,5 tok/s** sur le 8B

`scripts/lb_cuda.py` remplace Triton pour le décodage (T=1) par **deux kernels CUDA** par couche :

- **étage 1** (`z = (x·v2)V^T·s`, primaire + résiduel dans le même lancement) : un **warp par rang**,
  activations pré-multipliées en shared memory, réduction warp.
- **étage 2** (`y = u1p·(z_p U_p^T) + u1r·(z_r U_r^T)`) : un **lane par sortie**, facteurs **transposés
  au moment du pack** (`(W_R, out)`) pour des lectures coalescées, **split-K intra-bloc sur 6 warps**
  + réduction partagée (sans atomics), 4 accumulateurs pour casser la chaîne de dépendance.
- Les bits ne sont jamais matérialisés : extraction `(w >> j) & 1` → `±1` en FMA.

| Qwen3-8B @0,55 BPW (12 Go) | decode bs1 | prefill | pic VRAM |
|---|---|---|---|
| Triton + CUDA Graph (§6.10) | 64,4 tok/s | 2 332 tok/s | 2,98 Go |
| **CUDA fait main, eager** | 43,8 tok/s | — | 3,24 Go |
| **CUDA fait main + CUDA Graph** | **149,5 tok/s** (×2,3) | 2 331 tok/s | 3,24 Go |

Qualité inchangée : mêmes sorties (texte cohérent), PPL 24,48. Artefact : `logs/qwen3_8b_cuda_bench.json`.

**On passe de 10 % à 23 % du plafond mémoire** (~645 tok/s à 330 Go/s). Le reste est encore de la
latence par couche : 252 couches × ~27 µs. Leviers restants (mécaniques) : décomposer l'étage 1 en
split-K (il n'a que 1 152 warps, ~1 par SM par path), fusionner les deux étages en un noyau
persistant, et monter le split de l'étage 2 (6 warps actuellement).

Note de compilation : `nvcc 12.0` du système ne supporte pas gcc 13 → `-ccbin clang-14`
(`lb_cuda.build()`), et le shared memory dynamique des couches `fc1/fc2` (IN=12288, 96 Ko) exige
l'opt-in `cudaFuncAttributeMaxDynamicSharedMemorySize` (max 99 Ko par bloc en sm_89).

### 6.12 Réglage des kernels CUDA : où partent les 24 µs par couche

Mesure par étage (`mode` 1/2 du binding) sur une couche 4096×4096, r=576 :

| Étage | temps | plancher mémoire |
|---|---|---|
| 1 (`z = x V^T s`, 2 chemins, 590 Ko de bits) | **17,9 µs** | ~1,8 µs + staging de x |
| 2 (`y = u1p·z_p U_p^T + u1r·z_r U_r^T`, 590 Ko) | **13,2 µs** (dont 6,5 µs en pipeline) | ~1,8 µs |
| **total / couche** | **24,4 µs** | ~5,6 µs |

Deux corrections qui ont compté, et un échec instructif :

1. **Conflit de banques 32 voies dans l'étage 1** (les lanes lisaient le même banc à stride 32 floats) :
   layout shared en **plans de bits** (`x[w*32+j]` stocké à `j*W_IN + w`) → **43,2 → 17,9 µs**.
2. **Split-K intra-bloc sur 6 warps** à l'étage 2 (1 lane par sortie) + 4 accumulateurs :
   0,0588 → 0,0540 ms/couche.
3. **Rejeté** : l'identité `Σ(2b−1)x = 2Σbx − Σx` pour économiser 3 opérations sur 6 → **23,4 vs
   17,9 µs**, parce qu'elle relit tout le shared une seconde fois : le kernel est limité par la
   bande passante shared, pas par l'ALU.
4. **Rejeté** : supprimer le staging de `x` (lecture directe depuis le global/L2) → **44,3 vs
   28,6 µs**. Le staging shared, malgré sa duplication par bloc, reste nettement meilleur.

Effet bout-en-bout (Qwen3-8B @0,55, 12 Go) : **163,7 tok/s** sous CUDA Graph (161,7 avec 4
accumulateurs en moins, 57,7 en eager), 2 317 tok/s en prefill, 3,24 Go. Soit **~25 % du plafond
mémoire** (~645 tok/s), contre 10 % avant les kernels CUDA et 4 % avec Triton.

Balayages et variantes mesurées (toutes documentées) : blocs de l'étage 1 (56 optimal) ; split de
l'étage 2 (9 warps optimal) ; **8 chaînes d'accumulateurs** à l'étage 1 (161,7 → 163,7 tok/s, donc
la latence des FMA n'est pas le goulot) ; **rejetés** : lecture globale de `x` (−35 %), identité des
totaux (−24 %). Analyse du facteur 4 restant : ~24,5 µs par couche contre ~6 µs de plancher, sur une
chaîne de 252 couches strictement séquentielles ; sm_89 n'ayant pas de shared memory distribuée, un
noyau persistant ne gagnerait qu'un lancement par couche (~4 %), pas le facteur 4.

## 7. Référence communauté « H200 » — étalon réaliste (et validation de nos choix)

Le projet communautaire [LittleBitLLM/littlebit](https://huggingface.co/LittleBitLLM/littlebit)
publie la recette exacte et des mesures matérielles qui confirment nos analyses :

| Modèle / BPW | GPU | s/step | VRAM pic | Params entraînables | Init SVD+ITQ |
|---|---|---|---|---|---|
| Qwen3-0.6B @0.55 | 1×H100 80 Go | 1.03 | — | — | ~2,3 min |
| Qwen3-8B @0.55 | 1×H200 141 Go | 2.84 | ~107 Go | **3,7 B** | ~14 min |

Résultat publié (checkpoint *early*, **0,5 époque ≈ 10 350 steps ≈ 8,5 h sur H200**) :
Qwen3-8B @0.55 BPW → **PPL WikiText-2 24,48** (BF16 : 9,73), C4 32,10 (13,30), ARC-C 19,5 (à chance).

Enseignements retenus :
- Le nombre de paramètres entraînables est **énorme** (3,7 B pour un 8B à 0,55 BPW) → un QAT
  complet est hors de portée sur CPU ; même un opérateur « full GPU » se limite à 0,5 époque.
- `use_itq=True` (rotation **Joint-ITQ** de LittleBit-2) est **activé** dans leur recette
  (`--use_itq True --itq_n_iter 50`) : piste pour améliorer notre init (à tester localement).
- Leur `eval.py` souffre du même import circulaire DeepSpeed↔transformers (leur patch
  `eval-import-fix.patch` fait exactement ce que `scripts/lbcommon.py` fait ici).
- Confirmé : **le BPW annoncé porte sur les couches linéaires**, embeddings et `lm_head` restent BF16.

### 6.1 Checkpoint entraîné exécuté localement — **validation indépendante**

Le dépôt publié `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` (Qwen3-8B compressé à 0,55 BPW,
0,5 époque de distillation sur 1×H200) a été téléchargé (`models/lb-qwen3-8b-0.55bpw/`, 2,85 Go)
et exécuté **ici, sur CPU**, avec le loader officiel : 252 couches `LittleBitLinear` passées en mode
binarisé, **466 Mo de facteurs binaires + 24 Mo d'échelles** (soit ~0,49 BPW sur les linéaires).

| Métrique | Valeur publiée | **Notre mesure locale** |
|---|---|---|
| PPL WikiText-2 (146 chunks, seqlen 2048) | 24,48 | **24,4770** ✅ |
| Génération | — | `"The capital of France is"` → `" Paris, and the city is the capital of the French Republic. The capital is located in the French Riviera, which"` |
| Débit | — | 1,26 tok/s (CPU, fp32, 3 Go de RAM) |

C'est la double preuve attendue : (1) notre harnais de chargement/évaluation est **exact** (PPL
identique à 4 chiffres significatifs au chiffre publié), (2) un modèle LittleBit **entraîné**
génère du texte cohérent en local sur cette machine, sans GPU.

## 8. Limites assumées

- Le papier utilise **4×H100 et ~1B tokens** de QAT par configuration ; nous sommes sur CPU avec un
  budget de quelques millions de tokens. Les PPL finaux locaux seront donc **loin** des valeurs du
  papier : l'objet est de montrer un pipeline **correct et reproductible** (init → QAT → export →
  inférence locale), avec compression mémoire mesurée.
- Les embeddings et `lm_head` ne sont pas quantifiés (comme dans le code officiel : `lm_head`
  est exclu du patch), le BPW annoncé porte donc sur les couches linéaires internes.

## 9. Licences

- **Code upstream** (`SamsungLabs/LittleBit`) : Apache-2.0 — cloné dans `repo/` et **non vendu** ici
  (voir `UPSTREAM_NOTES.md` pour le commit exact et les correctifs nécessaires).
- **Ce dépôt** (scripts, rapports, README/NOTES) : travail original, à placer sous la licence de
  votre choix.
- **Checkpoint tiers évalué** `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` : CC BY-NC 4.0 (non
  commercial), plus la licence de `Qwen/Qwen3-8B`. Aucun poids n'est redistribué ici.
- **Modèles de base** `facebook/opt-125m` / `facebook/opt-1.3b` : licence Meta OPT (non redistribués ici).

## 10. Journal

- 2026-10-22 : env + repo + modèles ; tests unitaires OK ; sweep OPT-1.3B lancé ; premier
  checkpoint compressé OPT-125M (0.3 BPW) sauvegardé, rechargé et exécuté localement (PPL 2289).
- 2026-10-22 : pipeline complet reprenable (`run_full_pipeline.py`), garde VRAM (GPU caché si
  occupé), cron de surveillance GPU (30 min) ; découverte du checkpoint communautaire entraîné
  Qwen3-8B @0.55 BPW en cours de récupération.
- 2026-11-02 : meilleur modele : OPT-1.3B @0,55 BPW + ITQ, 6000 steps -> PPL 68,1 (x279 vs init),
  81 Mo de facteurs binaires, texte coherent, 69,9 tok/s ; ITQ = -29 % de PPL a budget egal ;
  limite identifiee : data-limited (5 epoques sur WikiText-2 train, 2 M tokens uniques).
- 2026-12-01 : **réglage CUDA** : conflit de banques shared corrigé par layout en plans de bits
  (étage 1 : 43,2 -> 17,9 µs) ; split-K étage 2 ; l'identité des totaux est **rejetée** (23,4 vs
  17,9 µs, limité par la bande passante shared). Par couche 24,4 µs, 8B à **147,5 tok/s** graph.
- 2026-12-01 : **kernels CUDA faits main** (2 lancements/couche, split-K, bits transposés) :
  Qwen3-8B @0,55 passe de 64,4 (Triton+graph) à **149,5 tok/s** (+2,3x) sous CUDA Graph, texte
  cohérent, 3,24 Go. On passe de 10 % à **23 % du plafond mémoire** (~645 tok/s).
- 2026-12-01 : **Qwen3-8B @0,55 BPW sur 12 Go** : 21,1 (eager 4 kernels) -> 31,4 (chemins fusionnés)
  -> 57,3 (CUDA Graph) -> **64,4 tok/s** (tuiles ajustées), 2 332 tok/s en prefill, **2,98 Go** de
  VRAM ; PPL 24,48 et texte cohérent. Chemin GEMV T=1 testé et **rejeté** (0,077 vs 0,064 ms/couche).
  Plafond: 252 couches séquentielles x 64 µs ; leviers restants = kernels CUDA warp-level + batch.
- 2026-12-01 : **intégration modèle complet** des kernels packés : PPL 68,077 vs 68,007 (Δ bruit),
  32/32 tokens identiques sous CUDA Graph. Eager 52 tok/s (overhead de 576 lancements/token) ->
  **155,6 tok/s sous graph** (parité avec la fusion, ×1,18 vs FP16), et surtout **90 Mo de poids en
  VRAM contre 1 265 Mo (14×)** / pic 1,62 vs 2,76 Go. Le 11,6× end-to-end reste hors d'atteinte à
  bs=1 : chaîne séquentielle de 144 couches, latence et non bande passante.
- 2026-12-01 : **11,6× atteint au niveau couche** : kernel Triton à facteurs 1-bit packés
  (dépliage en registres + split-K) -> MLP 28672x8192 @0,1 BPW en **0,059 ms vs 0,990 ms FP16 =
  x16,7** (14,5-17,8), erreur 4,6e-4. A T>=512 c'est le ratio de calcul (5,4x) qui borne -> x4,6-5,0.
- 2026-12-01 : CUDA Graphs (`graph_decode.py`) : 32/32 tokens identiques, +7 % seulement -> le
  goulot est l'utilisation GPU des petits GEMM, pas les lancements. Mesure batch : 161 -> 1 227 tok/s
  (bs1 -> bs8), 35 -> 263 Go/s = plafond mémoire ; 0,3 BPW ×1,48 vs FP16 à bs8.
- 2026-12-01 : **fusion d'inférence** (`fastlb.py`) : 2 GEMM/couche, 2 311 -> 694 noyaux/token,
  PPL identique. LittleBit passe de ×0,79/×0,54 (prefill/decode vs FP16) à **×1,33/×1,27** à 0,55 BPW,
  **×1,79/×1,33** à 0,3 et **×2,47/×1,32** à 0,1 (prefill bs8 : ×1,39/×1,88/×2,71).
- 2026-11-27 : section 6 « vitesse » : FP16 vs LittleBit sur OPT-1.3B @0,55/0,3/0,1 BPW.
  Prefill ×0,88 / ×1,00 / ×1,28 ; decode ×0,66 / ×0,57 / ×0,60 ; mémoire ×1,75 / ×2,95 / ×6,38.
  Aucun kernel CUDA dans le dépôt officiel -> le 11,6× du papier n'est pas reproductible en l'état.
- 2026-10-22 : reproduction exacte du FP du papier (OPT-1.3B **14,6237** vs 14,62) ; gain ITQ
  quantifié ; `RESULTS.md` généré ; QAT OPT-1.3B @0,1 BPW lancé ; publication de ce dépôt sur
  l'organisation GitHub JemaOS.
