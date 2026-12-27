import { onBeforeUnmount, onMounted, ref, type CSSProperties } from 'vue'

// iOS 软键盘可能只缩小可视区域，还会把页面向上推。保持底部输入区在可见范围内。
export function useVisualViewport() {
  const viewport = window.visualViewport
  const viewportStyle = ref<CSSProperties>({})
  const keyboardOpen = ref(false)

  function update() {
    if (!viewport || viewport.height <= 0 || Math.abs(viewport.scale - 1) > 0.01) {
      // 缩放时交给浏览器平移，避免把应用挤到放大后的视窗内。
      viewportStyle.value = {}
      keyboardOpen.value = false
      return
    }
    const inset = window.innerHeight - viewport.height
    keyboardOpen.value = inset > 100
    viewportStyle.value =
      inset > 1 || viewport.offsetTop > 0
        ? { top: `${Math.max(0, viewport.offsetTop)}px`, height: `${viewport.height}px` }
        : {}
  }

  onMounted(() => {
    update()
    viewport?.addEventListener('resize', update)
    viewport?.addEventListener('scroll', update)
    window.addEventListener('resize', update)
    window.addEventListener('pageshow', update)
  })

  onBeforeUnmount(() => {
    viewport?.removeEventListener('resize', update)
    viewport?.removeEventListener('scroll', update)
    window.removeEventListener('resize', update)
    window.removeEventListener('pageshow', update)
  })

  return { viewportStyle, keyboardOpen }
}
