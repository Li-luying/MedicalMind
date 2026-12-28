/** 只从受支持的阶段和计数生成文字，不渲染推理原文或工具数据。 */
const labels = new Map<string, string>([
  ['image', '识别图片中的信息'],
  ['analyze', '分析问题和回答要求'],
  ['verify', '正在核对医疗建议'],
  ['safety', '风险提示'],
  ['medical', '结合本次对话，确认健康咨询的重点'],
  ['chat', '理解你的消息，准备直接回复'],
  ['clarify', '判断还需要哪些信息才能回答'],
  ['confirmed', '结合你补充的信息继续分析'],
  ['decompose', '梳理需要分别解答的问题'],
  ['sleep', '聚焦睡眠质量和日常改善方法'],
  ['activity', '梳理日常运动量和适用人群'],
  ['hydration', '分析补水需求和影响因素'],
  ['range', '梳理常见参考范围和测量条件'],
  ['prevention', '聚焦日常防护和预防措施'],
  ['advice', '信息已足够，聚焦你关心的健康知识'],
  ['diet', '梳理饮食选择和注意事项'],
  ['medication', '关注用药注意事项与安全限制'],
  ['definition', '梳理疾病的含义和主要特点'],
  ['followup', '结合上文，聚焦这次追问'],
  ['consult', '分析相关健康建议和注意事项'],
  ['assess', '分析症状和需要留意的风险'],
  ['research', '梳理问题涉及的医学依据'],
  ['search', '在医学知识库中查找相关资料'],
  ['searched', '已完成医学知识库检索'],
  ['unavailable', '本次知识库检索未成功'],
  ['compose', '整理要点和适用范围，准备回答'],
  ['synthesize', '综合各方面的分析，整理回答'],
])

export function describeProgress(data?: Record<string, unknown>): string | undefined {
  if (typeof data?.stage !== 'string') return
  const label = labels.get(data.stage)
  const count = data.count
  if (typeof count !== 'number' || !Number.isInteger(count) || count < 0 || count > 100)
    return label
  if (data.stage === 'searched') {
    return count === 0 ? '知识库中没有匹配的资料' : `检索到 ${count} 条相关资料，核对适用性`
  }
  if (data.stage === 'clarify' && count > 1) return `第 ${count} 轮核对还需补充的信息`
  return label
}
