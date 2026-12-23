import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// GitHub Pages serves the site from /ragbase/.
export default defineConfig({ base: "/ragbase/", plugins: [react()] });
