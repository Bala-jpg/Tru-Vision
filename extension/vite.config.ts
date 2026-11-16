import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { copyFileSync, mkdirSync } from 'fs'
import { join, resolve } from 'path'

const copyMediaPipeWasm = {
  name: 'copy-mediapipe-wasm',
  closeBundle() {
    const sourceDir = resolve(__dirname, 'node_modules/@mediapipe/tasks-vision/wasm')
    const outputDir = resolve(__dirname, 'dist/mediapipe/wasm')
    mkdirSync(outputDir, { recursive: true })
    // The ESM glue is bundled into content.js. Copy only its matching WASM binary;
    // the classic-script loader relies on page script injection and is not used.
    copyFileSync(
      join(sourceDir, 'vision_wasm_module_internal.wasm'),
      join(outputDir, 'vision_wasm_module_internal.wasm')
    )
  },
}

// Custom configuration to output separate bundles for popup, offscreen, background, and content scripts
export default defineConfig({
  plugins: [react(), tailwindcss(), copyMediaPipeWasm],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: {
      input: {
        popup: resolve(__dirname, 'index.html'),
        offscreen: resolve(__dirname, 'src/offscreen/index.html'),
        background: resolve(__dirname, 'src/background/index.ts'),
        content: resolve(__dirname, 'src/content-script/index.ts'),
      },
      output: {
        entryFileNames: (chunkInfo) => {
          // Keep background and content scripts at the root and named simply for manifest.json reference
          if (chunkInfo.name === 'background' || chunkInfo.name === 'content') {
            return '[name].js'
          }
          return 'assets/[name]-[hash].js'
        },
        chunkFileNames: 'assets/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash].[ext]',
      },
    },
  },
})
