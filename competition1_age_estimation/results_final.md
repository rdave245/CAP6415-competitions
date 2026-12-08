Test images predicted by the model: 96 of 96

| Candidate | OOF MAE |
|---|---|
| run_all ensemble+snap **(final)** | 3.613 |
| prob top3/geo/median | 3.649 |
| run_all ensemble | 3.685 |
| prob top3/mean/median | 3.703 |
| prob top4/mean/median | 3.705 |
| blend run_all + prob all/geo/ev +snap | 3.708 |
| prob top4/geo/median | 3.743 |
| blend run_all + prob all/geo/ev | 3.789 |
| prob all/mean/median | 3.790 |
| prob all/geo/median | 3.825 |

Best single backbone (probability model, median decode): clipH_c0.7_emb 3.917, siglip_c1.0_emb 3.948, siglip_c0.7_emb 3.967, clip_c0.7_emb 4.021, clip_c1.0_emb 4.059, siglip2_c0.7_emb 4.269, dino_c0.7_emb 4.540, dino_c1.0_emb 4.691
