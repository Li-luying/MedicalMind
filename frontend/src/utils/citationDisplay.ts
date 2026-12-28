import type { Citation } from '../types'

// 只链接内置的两篇资料，不把上传内容或模型提供的任意 URL 变成站外入口。
const originals = [
  {
    filename: '52_medication_布洛芬.txt',
    source: 'NHS 成人布洛芬用药资料（中文整理）',
    publisher: 'NHS',
    url: 'https://www.nhs.uk/medicines/ibuprofen-for-adults/',
  },
  {
    filename: '53_medication_对乙酰氨基酚.txt',
    source: 'FDA 对乙酰氨基酚用药资料（中文整理）',
    publisher: 'FDA',
    url: 'https://www.fda.gov/drugs/safe-use-over-counter-pain-relievers-and-fever-reducers/acetaminophen',
  },
] as const

export function originalSource(cite: Citation) {
  if (typeof cite.content !== 'string') return
  return originals.find(
    (item) =>
      cite.filename === item.filename &&
      cite.doc_id === `lifestyle_${item.filename.slice(0, -4)}` &&
      cite.source === item.source &&
      cite.content.trimEnd().endsWith('\n' + item.url),
  )
}

// 仅当整个末尾与服务端生成的文件名列表逐条一致时，才由可展开的资料卡代替。
// 用户撰写的同名小节、历史缺失的来源和流式片段均应保留原文。
export function withoutDuplicateReferences(text: string, sources: Citation[]) {
  if (!sources.length) return text
  const rows = sources.map((c) => `[${c.index}]` + (c.filename ? ' ' + c.filename : ''))
  const suffix = '\n\n## 参考资料\n\n' + rows.join('\n\n')
  const full = text.trimEnd()
  if (!full.endsWith(suffix)) return text
  return full.slice(0, -suffix.length).trimEnd() || text
}
