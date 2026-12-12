import { defineConfig } from "vite";

// Relative paths so the built page works from any folder, GitHub Pages included.
export default defineConfig({
  base: "./",
  server: { port: 5173 },
});
