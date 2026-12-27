/// <reference types="vitest/jsdom" />
import { vi } from 'vitest'

// Node 可能提供未启用的同名存储。测试始终使用当前 jsdom 窗口的隔离存储。
vi.stubGlobal('localStorage', jsdom.window.localStorage)
vi.stubGlobal('sessionStorage', jsdom.window.sessionStorage)
