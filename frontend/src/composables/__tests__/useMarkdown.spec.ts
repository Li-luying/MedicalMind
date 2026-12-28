import { describe, it, expect } from 'vitest'
import { useMarkdown } from '../useMarkdown'

describe('useMarkdown', () => {
  const { render } = useMarkdown()
  const sources = new Set([1, 2, 3])

  it('应渲染基本 Markdown 为 HTML', () => {
    const html = render('**粗体**')
    expect(html).toContain('<strong>粗体</strong>')
  })

  it('应渲染标题', () => {
    const html = render('# 标题')
    expect(html).toContain('<h1>标题</h1>')
  })

  it('应在代码块中保护引用格式不被转换', () => {
    const html = render('```\nconst x = [1,2,3]\n```')
    expect(html).toContain('[1,2,3]')
    expect(html).not.toContain('citation-ref')
  })

  it('应将引用标注 [N] 转换为可点击上标', () => {
    const html = render('详见 [1] 和 [2,3]', sources)
    expect(html).toContain('citation-ref')
    expect(html).toContain('data-refs="1"')
    expect(html).toContain('data-refs="2,3"')
  })

  it('应处理范围引用 [1-3]', () => {
    const html = render('详见 [1-3]', sources)
    expect(html).toContain('citation-ref')
    expect(html).toContain('data-refs="1,2,3"')
  })

  it('无证据、编号不全、链接或代码里的数字不创建引用按钮', () => {
    expect(render('[1]')).not.toContain('citation-ref')
    const raw = '[2-4] [1,9] [0] [1](https://example.org) [a [2]](https://example.org) `[2]`'
    expect(render(raw, sources)).not.toContain('citation-ref')
    expect(render('[1， 2 - 3]', sources)).toContain('data-refs="1,2,3"')
  })

  it('应过滤危险 HTML', () => {
    const html = render('<script>alert("xss")</script>')
    expect(html).not.toContain('<script>')
  })

  it('不从回答自动加载外部图片，保留普通链接', () => {
    const html = render(
      '![插图](https://example.test/preview.png) [说明](https://example.test/note)',
    )
    expect(html).not.toContain('<img')
    expect(html).not.toContain(' src=')
    expect(html).toContain('href="https://example.test/note"')
  })

  it('保留过大或不合法的范围为文字', () => {
    for (const citation of [
      '[1-500]',
      '[3-1]',
      '[1-50,51]',
      '[999999999999999999-999999999999999999]',
    ]) {
      const html = render(citation, new Set(Array.from({ length: 500 }, (_, i) => i + 1)))
      expect(html).not.toContain('citation-ref')
      expect(html).toContain(citation)
    }
  })

  it('空字符串应正常返回', () => {
    const html = render('')
    expect(html).toBeDefined()
  })
})
