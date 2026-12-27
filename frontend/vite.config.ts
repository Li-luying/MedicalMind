import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import tailwindcss from '@tailwindcss/vite'

// 新模块默认需要登录。公共区只有首屏与登录必需依赖，管理页面单独验证角色。
const entryChunks = new Set(['LoginView', 'vendor-vue', 'privateStorage', 'rolldown-runtime'])
const operatorChunks = new Set([
  'OLayout',
  'DashboardView',
  'TraceView',
  'EvolutionView',
  'EvaluationView',
  'KnowledgeView',
  'QQBotView',
])

export default defineConfig({
  plugins: [
    vue(),
    tailwindcss(),
    {
      name: 'protect-application-modules',
      apply: 'build',
      enforce: 'post',
      async renderChunk(code, chunk) {
        if (!chunk.moduleIds.some((id) => id.includes('/src/') && !id.includes('/node_modules/')))
          return null
        const { default: obfuscator } = await import('javascript-obfuscator')
        const result = obfuscator.obfuscate(code, {
          target: 'browser-no-eval',
          compact: true,
          sourceMap: false,
          seed: 9183,
          ignoreImports: true,
          // 保持模块装载、按需预取和内容哈希在 Vite 最后阶段可解析。
          reservedStrings: ['__VITE', '!~\\{', '\\.(?:css|js)$', '^assets/'],
          stringArray: true,
          stringArrayEncoding: ['base64'],
          stringArrayThreshold: 0.6,
          stringArrayRotate: false,
          controlFlowFlattening: false,
          debugProtection: false,
          selfDefending: false,
        })
        return { code: result.getObfuscatedCode(), map: null }
      },
    },
    {
      name: 'production-content-policy',
      apply: 'build',
      transformIndexHtml() {
        return [
          {
            tag: 'meta',
            injectTo: 'head-prepend',
            attrs: {
              'http-equiv': 'Content-Security-Policy',
              content: [
                "default-src 'none'",
                "script-src 'self'",
                "connect-src 'self'",
                "style-src 'self' 'unsafe-inline'",
                "img-src 'self' data: blob:",
                "font-src 'self' data:",
                "base-uri 'none'",
                "form-action 'self'",
                "object-src 'none'",
              ].join('; '),
            },
          },
        ]
      },
    },
  ],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on('proxyRes', (proxyRes) => {
            // 禁用 SSE 流的缓冲
            if (proxyRes.headers['content-type']?.includes('text/event-stream')) {
              proxyRes.headers['cache-control'] = 'no-cache'
              proxyRes.headers['x-accel-buffering'] = 'no'
            }
          })
        },
      },
      '/uploads': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    target: 'es2020',
    sourcemap: false,
    chunkSizeWarningLimit: 500,
    rolldownOptions: {
      output: {
        entryFileNames: 'assets/p-[hash].js',
        chunkFileNames(chunk) {
          const prefix = entryChunks.has(chunk.name)
            ? 'p'
            : operatorChunks.has(chunk.name)
              ? 'o'
              : 'r'
          return `assets/${prefix}-[hash].js`
        },
        assetFileNames(asset) {
          if (asset.names.some((name) => operatorChunks.has(name.replace(/\.css$/, ''))))
            return 'assets/o-[hash][extname]'
          return asset.names.some((name) => name === 'index.css' || name === 'LoginView.css')
            ? 'assets/p-[hash][extname]'
            : 'assets/r-[hash][extname]'
        },
        manualChunks(id: string) {
          if (
            id.includes('node_modules/vue') ||
            id.includes('node_modules/vue-router') ||
            id.includes('node_modules/pinia')
          ) {
            return 'vendor-vue'
          }
          if (id.includes('node_modules/markdown-it') || id.includes('node_modules/dompurify')) {
            return 'vendor-markdown'
          }
        },
      },
    },
  },
})
