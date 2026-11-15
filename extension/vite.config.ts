import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { copyFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'fs'
import { join, resolve } from 'path'

const copyMediaPipeWasm = {
  name: 'copy-mediapipe-wasm',
  closeBundle() {
    const sourceDir = resolve(__dirname, 'node_modules/@mediapipe/tasks-vision/wasm')
    const outputDir = resolve(__dirname, 'dist/mediapipe/wasm')
    mkdirSync(outputDir, { recursive: true })
    for (const file of readdirSync(sourceDir)) {
      if (file === 'vision_wasm_internal.wasm') {
        copyFileSync(join(sourceDir, file), join(outputDir, file))
      } else if (file === 'vision_wasm_internal.js') {
        let code = readFileSync(join(sourceDir, file), 'utf-8')
        code = code.replace(
          'var ModuleFactory = (() => {',
          'var ModuleFactory = (typeof self !== "undefined" ? self : typeof globalThis !== "undefined" ? globalThis : this).ModuleFactory = (() => {'
        )
        if (!code.includes('self.ModuleFactory = ModuleFactory')) {
          code += '\nif (typeof ModuleFactory !== "undefined") { try { self.ModuleFactory = ModuleFactory; globalThis.ModuleFactory = ModuleFactory; window.ModuleFactory = ModuleFactory; } catch(e) {} }\n'
        }
        writeFileSync(join(outputDir, file), code, 'utf-8')
      }
    }

    // Fix MediaPipe's script injection in Chrome Extension isolated world:
    // In content scripts, document.createElement('script') appends into page DOM,
    // so self.ModuleFactory inside the isolated world is never populated.
    // By fetching the script and evaluating it directly in the isolated context,
    // self.ModuleFactory is guaranteed to exist.
    const contentJsPath = resolve(__dirname, 'dist/content.js')
    if (readFileSync(contentJsPath, 'utf-8').includes('!self.ModuleFactory')) {
      let contentJs = readFileSync(contentJsPath, 'utf-8')
      contentJs = contentJs.replace(
        'if(typeof importScripts!=`function`){let t=document.createElement(`script`);return t.src=e.toString(),t.crossOrigin=`anonymous`,new Promise((e,n)=>{t.addEventListener(`load`,()=>{e()},!1),t.addEventListener(`error`,e=>{n(e)},!1),document.body.appendChild(t)})}',
        'if(typeof importScripts!=`function`){const code=await(await fetch(e.toString())).text();(new Function(code))();return}'
      )
      writeFileSync(contentJsPath, contentJs, 'utf-8')
    }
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
