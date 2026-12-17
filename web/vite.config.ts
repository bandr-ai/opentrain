import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built into the Python package; the OpenTrain server serves it at /.
// `pnpm dev` proxies the API to a running server (opentrain serve, default port 7477).
const target = process.env.OPENTRAIN_URL || "http://127.0.0.1:7477";
// the server refuses any Origin but its own address (another port is another site), so the proxy speaks as it
const api = { target, changeOrigin: true, headers: { origin: target } };

export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "../src/opentrain/web/app", emptyOutDir: true, assetsDir: "assets", sourcemap: false },
  server: {
    proxy: {
      "/api": api,
      "/auth": api,
    },
  },
});
