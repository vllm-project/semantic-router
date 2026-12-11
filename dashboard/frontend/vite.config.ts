import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'node:path'

// https://vite.dev/config/
export default defineConfig({
  // Relative asset URLs resolve against the <base href> the dashboard backend
  // writes into index.html, so one build serves at the root or under a prefix.
  base: './',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(import.meta.dirname, './src'),
    },
  },
  server: {
    port: 3001,
    fs: {
      // The public Model Hub snapshot is shared with the website instead of
      // being checked in twice under both frontend trees.
      allow: [path.resolve(import.meta.dirname, '../..')],
    },
    proxy: {
      '/api': {
        target: 'http://localhost:8700',
        changeOrigin: true,
      },
      '/embedded': {
        target: 'http://localhost:8700',
        changeOrigin: true,
      },
      '/healthz': {
        target: 'http://localhost:8700',
        changeOrigin: true,
      },
      '/openapi.json': {
        target: 'http://localhost:8700',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    sourcemap: false,
    rollupOptions: {
      // The design system is pure components imported through one barrel; without this every page, the first
      // one included, would ship every pattern it re-exports. Its CSS comes in through index.css.
      treeshake: {
        moduleSideEffects: (id: string) => (/\/src\/ui\/.+\.tsx?$/.test(id) ? false : undefined),
      },
      output: {
        manualChunks(id) {
          if (
            id.includes('/node_modules/react/') ||
            id.includes('/node_modules/react-dom/') ||
            id.includes('/node_modules/react-router/') ||
            id.includes('/node_modules/react-router-dom/')
          ) {
            return 'react-vendor'
          }
        },
      },
    },
  },
})
