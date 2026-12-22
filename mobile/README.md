# DermaPredict Offline iPhone App (PWA)

A self-contained Progressive Web App that runs DermaPredict **100% locally on your iPhone** using ONNX Runtime Web (single-threaded WebAssembly) — no Mac, Xcode, or backend server required.

> **Medical Disclaimer:** This app is strictly for educational and research purposes. It is **not** a medical device and does **not** provide a formal diagnosis. Always consult a qualified dermatologist or dermapathologist.

## What's Inside

- `index.html`, `styles.css`, `app.js` — Mobile-first iPhone UI with camera/library capture, optional patient metadata form (family history, age, sex, lesion location), probability bars, and an in-app install guide.
- `model/skin_cancer_model.onnx` — Exported PyTorch CNN (`4.22 MB`, opset 17).
- `model/metadata.json` — Exact scikit-learn `LogisticRegression` weights (`coef`, `intercept`), label encodings (`sexMap`, `locMap`, `resultMap`), and fusion constants.
- `vendor/` — Vendored `onnxruntime-web` (`1.31.1`) single-threaded WASM runtime so the app has zero external CDN dependencies.
- `sw.js` — Offline Service Worker that precaches the app shell, model, WASM runtime, and icons for Airplane Mode use.
- `manifest.webmanifest` & `icons/` — Standalone Home Screen metadata and iOS app icons (`180×180`, `192×192`, `512×512`, maskable `512×512`).

## Install on Your iPhone (Recommended: Full Offline Mode)

iOS Safari requires **HTTPS** to activate Service Workers (offline caching). Host the `mobile/` folder on any free static host:

- **GitHub Pages:** Deploy the `mobile/` directory (for example, via a Pages action or publishing `mobile/` as the site root).
- **Netlify / Cloudflare Pages:** Drag and drop the `mobile/` folder (or point the build output directory to `mobile/`).

Then on your iPhone:
1. Open the HTTPS URL in **Safari**.
2. Wait until the top status dot turns green (`Ready · Offline Capable`).
3. Tap **Share → Add to Home Screen → Add**.
4. Launch **DermaPredict** from your Home Screen. Once cached, it works completely offline (even in Airplane Mode) and photos never leave your device.

## Run Locally on Wi-Fi (Quick Test)

You can also serve `mobile/` directly from a computer on the same Wi-Fi network:

```bash
python3 -m http.server 8765 --directory mobile
```

- On the computer itself, `http://127.0.0.1:8765` enables full Service Worker offline caching.
- On an iPhone over plain HTTP (`http://<computer-lan-ip>:8765`), on-device ONNX inference still runs locally, though iOS Safari disables Service Worker offline caching without HTTPS.

## Regenerating the Mobile Model Assets

If you retrain `skin_cancer_model.pth` or `logistic.pkl`, regenerate `mobile/model/skin_cancer_model.onnx` and `mobile/model/metadata.json` from the repository root:

```bash
pip install torch torchvision scikit-learn joblib onnx
python3 export_mobile.py
```

Note: `vendor/` uses single-threaded WASM (`ort.env.wasm.numThreads = 1`) so it works on iOS Safari and static hosts without requiring `COOP`/`COEP` (`SharedArrayBuffer`) headers.
