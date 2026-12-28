import MarkdownIt from 'markdown-it'
import DOMPurify from 'dompurify'

const md = new MarkdownIt({
  html: false,
  linkify: true,
  typographer: true,
}).disable('image') // 模型回复不得在用户打开对话时自动访问第三方图片

// 只处理 Markdown 解析器生成的普通文字。数字链接、链接目标和代码不属于引用。
const marker = /\[([\d,，\t -]{1,128})\]/g
interface RenderContext {
  sources?: ReadonlySet<number>
  linkDepth: number
}

const renderText = md.renderer.rules.text!
md.renderer.rules.text = (tokens, idx, options, env: RenderContext, renderer) => {
  const text = renderText(tokens, idx, options, env, renderer)
  const sources = env.sources
  if (env.linkDepth || !sources?.size || !text.includes('[')) return text
  return text.replace(marker, (match, nums: string) => {
    const refs: number[] = []
    for (const part of nums.split(/[,，]/)) {
      const range = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(part.trim())
      if (!range) return match
      const start = Number(range[1])
      const end = Number(range[2] ?? range[1])
      if (
        !Number.isSafeInteger(start) ||
        !Number.isSafeInteger(end) ||
        start < 1 ||
        start > end ||
        end - start >= 50 ||
        refs.length + end - start >= 50
      )
        return match
      for (let n = start; n <= end; n++) {
        if (!sources.has(n)) return match
        refs.push(n)
      }
    }
    return `<button type="button" class="citation-ref" data-refs="${[...new Set(refs)].join(',')}" aria-label="查看引用来源 ${nums}">${match}</button>`
  })
}

for (const type of ['link_open', 'link_close']) {
  md.renderer.rules[type] = (tokens, idx, options, env: RenderContext, renderer) => {
    env.linkDepth += type === 'link_open' ? 1 : -1
    return renderer.renderToken(tokens, idx, options)
  }
}

export function useMarkdown() {
  function render(content: string, sources?: ReadonlySet<number>): string {
    const raw = md.render(content, { sources, linkDepth: 0 })
    return DOMPurify.sanitize(raw, {
      USE_PROFILES: { html: true },
      FORBID_TAGS: ['img', 'video', 'audio', 'iframe', 'form', 'style'],
      FORBID_ATTR: ['style'],
    })
  }

  return { render }
}
