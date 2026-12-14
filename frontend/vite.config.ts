import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { alphaTab } from "@coderline/alphatab/vite";

export default defineConfig({
  plugins: [react(), tailwindcss(), alphaTab()],
  server: {
    port: 5173,
    proxy: { "/api": { target: process.env.MUSIFIND_API ?? "http://127.0.0.1:8000", changeOrigin: false } },
  },
});
