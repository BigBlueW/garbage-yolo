# 校正 RGB-D 堆疊範例

三組來自原 robotic-garbage-obb/test 的 RGB-D 圖片，附原始 uint16 mm 深度與相機內參，不需相機即可測試。

先在本儲存庫執行 `git lfs pull`，再用已安裝 requirements.txt 的環境執行：

```bash
python test_gui.py --path examples/depth_order
```

開啟 Grasp Order，再切換 Depth Order (experimental) 比較。深度證據不足會保留 RGB 順序；這批範例不保證出現重排，不能據此宣稱辨識準確度提升。
