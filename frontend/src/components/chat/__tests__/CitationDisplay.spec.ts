import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import { nextTick } from 'vue'
import type { Citation } from '../../../types'
import { originalSource, withoutDuplicateReferences } from '../../../utils/citationDisplay'
import CitationPopover from '../CitationPopover.vue'

const nhs = 'https://www.nhs.uk/medicines/ibuprofen-for-adults/'
const fda =
  'https://www.fda.gov/drugs/safe-use-over-counter-pain-relievers-and-fever-reducers/acetaminophen'

function entry(index: number, filename: string, source: string, url: string): Citation {
  return {
    index,
    doc_id: 'lifestyle_' + filename.slice(0, -4),
    source,
    disease: filename.split('_')[2]!.slice(0, -4),
    type: 'lifestyle',
    filename,
    score: 0.9,
    snippet: '公开资料摘要',
    content: '公开资料摘要\n\n资料来源\n' + url + '\n',
  }
}

const a = entry(1, '52_medication_布洛芬.txt', 'NHS 成人布洛芬用药资料（中文整理）', nhs)
const b = entry(4, '53_medication_对乙酰氨基酚.txt', 'FDA 对乙酰氨基酚用药资料（中文整理）', fda)

describe('引用来源展示', () => {
  it('仅移除与真实来源逐条对应的文件名列表，保持原编号和正文', () => {
    const body = '正文[1,4]。\n\n## 参考资料\n\n需要特别说明的依据。'
    const answer = body + '\n\n## 参考资料\n\n[1] ' + a.filename + '\n\n[4] ' + b.filename + '\n'
    expect(withoutDuplicateReferences(answer, [a, b])).toBe(body)
    expect(withoutDuplicateReferences(answer, [a])).toBe(answer)
    expect(withoutDuplicateReferences(answer, [b, a])).toBe(answer)
    expect(withoutDuplicateReferences(body, [a])).toBe(body)
    expect(withoutDuplicateReferences(answer + '补充文字', [a, b])).toBe(answer + '补充文字')
  })

  it('仅为匹配的两篇内置资料给出站外原文，站外请求不传页面地址', async () => {
    const view = mount(CitationPopover, {
      props: { anchorEl: document.createElement('button'), citations: [a, b], refNumbers: [4, 1] },
    })
    try {
      await nextTick()
      const popup = document.querySelector('[role="dialog"]')!
      const links = Array.from(popup.querySelectorAll('a'))
      expect(links.map((link) => link.href)).toEqual([fda, nhs])
      expect(popup.textContent).toContain('用药资料')
      expect(popup.textContent).not.toContain('疾病：')
      expect(popup.textContent).not.toContain('lifestyle')
      for (const link of links) {
        expect(link.getAttribute('target')).toBe('_blank')
        expect(link.getAttribute('rel')).toBe('noopener noreferrer')
        expect(link.getAttribute('referrerpolicy')).toBe('no-referrer')
      }
    } finally {
      view.unmount()
    }
  })

  it.each([
    { content: '' },
    { content: null },
    { content: a.content.trim() + '?x=1' },
    { content: '文本\nhttps://example.org/' },
    { filename: 'fake.txt' },
    { doc_id: 'other' },
    { source: '自建' },
    { content: b.content },
  ])('非内置或不完整的来源不添加链接 %o', (patch) => {
    expect(originalSource({ ...a, ...patch } as Citation)).toBeUndefined()
  })
})
