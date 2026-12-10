import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev the API is proxied under /api, so the browser talks to one origin (no CORS);
// in Docker nginx does the same proxying.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.API_URL ?? "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
