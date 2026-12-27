<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  clearBot,
  configureBot,
  getBotStatus,
  startBinding,
  type BotStatus,
  type ReplyMode,
} from '../api/qqBot'

const status = ref<BotStatus | null>(null)
const modes = [
  { value: 'mention', label: '仅 @', detail: '只回答明确 @ 机器人的消息。' },
  {
    value: 'natural',
    label: '自然参与',
    detail: '回应问候、提问和心情分享。普通接话间隔 90 秒，健康话题 15 秒。',
  },
  {
    value: 'lively',
    label: '活泼搭子',
    detail: '日常小事和玩笑也会接话。普通接话间隔 20 秒，健康话题 8 秒。',
  },
] as const
const mode = ref<ReplyMode>('mention')
const modeLabel = computed(() => modes.find((item) => item.value === mode.value)?.label)
const groupGuide = computed(() =>
  [
    '417 健康管家是 MedicalMind 的群聊 AI 助手，所有问答全群可见。请勿发送病历、照片或联系方式。',
    mode.value === 'mention'
      ? '每次请 @ 机器人。发送「开始问诊」开启多轮问诊。'
      : 'QQ 会把普通群消息推送到服务器，在本地筛选。发送「417 开始问诊」开启多轮问诊。',
    '平时只把要回答的单条消息交给模型。主动问诊后会附带本次问卷和本人最近四轮问答，其他成员的问诊单独处理。',
    '可以直接描述症状，也可以选 A 或多选 A、C。可回复「跳过」「重复问题」「结束问诊」。',
    '30 分钟未继续就清除临时上下文。群内消息仍可见。健康建议不能替代医生诊疗，紧急情况请及时就医。',
  ].join('\n'),
)
const appId = ref('')
const secret = ref('')
const group = ref('')
const command = ref('')
const busy = ref(false)
const message = ref('')
const error = ref('')
const callback = window.location.origin + '/api/qq-bot/webhook'
const hasCredentials = computed(
  () => status.value?.has_secret && appId.value === status.value.app_id,
)
const changed = computed(
  () =>
    !!secret.value ||
    appId.value !== status.value?.app_id ||
    group.value !== status.value?.group_openid ||
    mode.value !== status.value?.reply_mode,
)
const canSave = computed(
  () =>
    /^[0-9]{5,24}$/.test(appId.value) && (hasCredentials.value || !!secret.value) && changed.value,
)
const stateLabel = computed(() => {
  if (!status.value?.has_secret) return '待配置'
  if (status.value.enabled) return '回复已开启'
  return status.value.group_openid ? '回复已关闭' : '待绑定测试群'
})

function sync(saved: BotStatus) {
  status.value = saved
  appId.value = saved.app_id
  group.value = saved.group_openid
  mode.value = saved.reply_mode
  secret.value = ''
  if (saved.candidate || saved.enabled || !saved.has_secret) command.value = ''
}

async function run(action: () => Promise<void>) {
  if (busy.value) return
  busy.value = true
  error.value = message.value = ''
  try {
    await action()
  } catch (e) {
    const response = (e as { response?: { status: number; data?: { detail?: string } } }).response
    error.value =
      response && [409, 422].includes(response.status) && typeof response.data?.detail === 'string'
        ? response.data.detail
        : '操作未完成，请检查登录状态并刷新重试。'
  } finally {
    secret.value = ''
    busy.value = false
  }
}

function refresh() {
  void run(async () => {
    sync(await getBotStatus())
    if (command.value && !status.value?.candidate)
      message.value = '尚未收到绑定指令，过期后可重新生成。'
  })
}

function save() {
  const current = status.value
  if (!current || current.enabled || !canSave.value) return
  void run(async () => {
    sync(
      await configureBot({
        revision: current.revision,
        app_id: appId.value,
        reply_mode: mode.value,
        enabled: false,
        group_openid: hasCredentials.value ? group.value : '',
        ...(secret.value ? { app_secret: secret.value } : {}),
      }),
    )
    command.value = ''
    message.value = '配置已保存，群回复仍处于关闭状态。'
  })
}

function bind() {
  const current = status.value
  if (!current || !current.has_secret || current.enabled || changed.value) return
  void run(async () => {
    command.value = (await startBinding(current.revision)).command
    current.candidate = ''
  })
}

function toggle() {
  const current = status.value
  if (!current?.has_secret || !current.group_openid || changed.value) return
  const notice =
    current.reply_mode === 'mention'
      ? '只处理 @ 机器人的消息。'
      : 'QQ 会推送普通群消息。平时先筛选，只把选中回答的单条文本交给模型。'
  if (
    !current.enabled &&
    !window.confirm(
      `确认只在测试群 ${current.group_openid} 开启「${modeLabel.value}」？${notice}主动开始问诊后，模型会看到该成员本次问卷和最近四轮问答，30 分钟未继续即清除上下文。回答全群可见，请先告知成员。`,
    )
  )
    return
  void run(async () => {
    sync(
      await configureBot({
        revision: current.revision,
        app_id: current.app_id,
        reply_mode: current.reply_mode,
        group_openid: current.group_openid,
        enabled: !current.enabled,
      }),
    )
    message.value = current.enabled
      ? '群回复已关闭。'
      : `已开启指定测试群的「${modeLabel.value}」。`
  })
}

function clear() {
  const current = status.value
  if (!current || !window.confirm('关闭群回复并清除本机保存的 QQ 凭据和群绑定？')) return
  void run(async () => {
    sync(await clearBot(current.revision))
    message.value = '已清除本机配置。'
  })
}

async function copy(text: string) {
  try {
    await navigator.clipboard.writeText(text)
    error.value = ''
    message.value = '已复制'
  } catch {
    error.value = '无法自动复制，请选取文字手动复制。'
  }
}
onMounted(refresh)
</script>

<template>
  <div class="surface-page-o h-full overflow-y-auto p-4 sm:p-6">
    <div class="mx-auto max-w-3xl space-y-4 text-sm text-slate-700">
      <header class="flex flex-wrap items-center justify-between gap-3">
        <h2 class="text-lg font-semibold text-slate-900">417 健康管家</h2>
        <span
          v-if="status"
          class="rounded-full px-3 py-1 text-xs font-medium"
          :class="
            status.enabled ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-200 text-slate-700'
          "
          >{{ stateLabel }}</span
        >
      </header>
      <p class="leading-6">
        417
        只为一个已绑定的测试群服务。成员主动开始问诊后，使用与网页版相同的追问、知识检索和多专科分析。不关联网页账号和个人档案。
      </p>
      <section
        v-if="status"
        class="space-y-3 rounded-2xl border border-indigo-100 bg-indigo-50 p-4 text-indigo-950"
      >
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="font-semibold">群内临时问诊</h3>
          <button
            type="button"
            class="font-medium text-indigo-700 underline"
            @click="copy(groupGuide)"
          >
            复制群内使用说明
          </button>
        </div>
        <p class="leading-6">
          <span class="font-semibold">{{
            mode === 'mention' ? '@ 机器人 开始问诊' : '417 开始问诊'
          }}</span>
          · 逐题回答或跳过 · 继续追问 · <span class="font-semibold">结束问诊</span>
        </p>
        <p v-if="mode === 'mention'" class="text-xs leading-5">
          仅 @ 模式下，每次回答和结束问诊都需要 @ 机器人。
        </p>
        <p class="leading-6">
          问答全群可见，请先告知成员。模型仅在本人主动开始问诊后接收本次问卷和最近四轮问答。 30
          分钟没有继续、本人结束问诊或关闭群回复时，本站清除临时上下文。管理端不提供聊天记录。
        </p>
        <details class="text-slate-700">
          <summary class="cursor-pointer font-medium">预览群内使用说明</summary>
          <p class="mt-2 whitespace-pre-line leading-6">{{ groupGuide }}</p>
        </details>
      </section>
      <div v-if="error" role="alert" class="rounded-xl bg-red-50 p-3 text-red-800">
        {{ error }}
        <button class="ml-2 underline" :disabled="busy" @click="refresh">刷新</button>
      </div>
      <p v-if="message" role="status" class="rounded-xl bg-indigo-50 p-3 text-indigo-800">
        {{ message }}
      </p>
      <p v-if="!status && busy">正在读取配置…</p>
      <form v-if="status" class="space-y-4" autocomplete="off" @submit.prevent="save">
        <fieldset :disabled="busy" class="min-w-0 space-y-4">
          <section class="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
            <h3 class="font-semibold text-slate-900">1 连接 QQ 开放平台</h3>
            <p class="mt-2 leading-6 text-slate-600">
              在
              <a
                href="https://q.qq.com/"
                target="_blank"
                rel="noreferrer"
                class="text-indigo-700 underline"
                >QQ 开放平台</a
              >
              创建机器人后保存凭据。密钥仅提交到本服务，保存后无法在页面查看。
            </p>
            <div class="mt-4 grid gap-4 sm:grid-cols-2">
              <label
                >AppID
                <input
                  v-model.trim="appId"
                  class="field"
                  inputmode="numeric"
                  pattern="[0-9]{5,24}"
                  maxlength="24"
                  autocomplete="off"
                  placeholder="机器人应用 ID"
                  required
                  :disabled="status.enabled"
                />
              </label>
              <label
                >AppSecret
                <input
                  v-model="secret"
                  class="field"
                  type="password"
                  autocomplete="new-password"
                  minlength="8"
                  maxlength="128"
                  :required="!hasCredentials"
                  :disabled="status.enabled"
                  :placeholder="hasCredentials ? '已保存，留空保持不变' : '仅在此处填写密钥'"
                />
              </label>
            </div>
            <button v-if="!status.enabled" type="submit" class="primary mt-4" :disabled="!canSave">
              保存配置
            </button>
          </section>
          <section
            class="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
          >
            <h3 class="font-semibold text-slate-900">2 选择参与方式</h3>
            <fieldset class="grid min-w-0 gap-2 sm:grid-cols-3" :disabled="status.enabled">
              <legend class="sr-only">群聊参与方式</legend>
              <label
                v-for="item in modes"
                :key="item.value"
                class="rounded-xl border p-3"
                :class="[
                  mode === item.value
                    ? 'border-indigo-500 bg-indigo-50 text-indigo-950'
                    : 'border-slate-200',
                  status.enabled ? 'cursor-default' : 'cursor-pointer',
                ]"
              >
                <span class="flex items-center gap-2 font-semibold">
                  <input
                    v-model="mode"
                    type="radio"
                    name="reply-mode"
                    :value="item.value"
                    :aria-label="item.label"
                    :disabled="status.enabled"
                    class="size-4 accent-indigo-700"
                  />
                  {{ item.label }}
                </span>
                <span class="mt-1 block text-xs leading-5 text-slate-600">{{ item.detail }}</span>
              </label>
            </fieldset>
            <p
              v-if="mode !== 'mention'"
              class="rounded-lg bg-amber-50 p-3 leading-6 text-amber-950"
            >
              群内授权后，QQ
              会向服务器推送普通群消息。平时只把筛选后要回答的单条文本交给模型，本站不保存群聊正文到数据库。点名、@、问诊和紧急情况不受接话间隔限制。
            </p>
            <p v-if="status.enabled" class="text-slate-600">请先关闭群回复，再更改参与方式。</p>
            <button
              v-else-if="hasCredentials && mode !== status.reply_mode"
              type="submit"
              class="secondary"
              :disabled="!canSave"
            >
              保存参与方式
            </button>
          </section>
          <section
            class="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
          >
            <h3 class="font-semibold text-slate-900">3 订阅 QQ 事件</h3>
            <p class="break-words leading-6">
              在 QQ 开放平台选择 Webhook，填写下方地址，选择「部分接收」并订阅群 @ 事件
              <code class="break-all text-xs">GROUP_AT_MESSAGE_CREATE</code>。
              <template v-if="mode !== 'mention'">
                另选群消息事件创建
                <code class="break-all text-xs">GROUP_MESSAGE_CREATE</code
                >，在目标群将机器人接收范围设为「全部」。平台或群未授权时，普通消息不会送达。
              </template>
            </p>
            <p class="text-xs leading-5 text-slate-500">
              参与方式只控制本站如何处理消息。切回仅 @ 时，请同步取消 QQ 平台的普通消息订阅。
            </p>
            <div
              class="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 p-3"
            >
              <code class="min-w-0 select-all break-all text-xs">{{ callback }}</code>
              <button type="button" class="text-indigo-700" @click="copy(callback)">
                复制地址
              </button>
            </div>
          </section>
          <section
            class="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
          >
            <h3 class="font-semibold text-slate-900">4 核对测试群并开启回复</h3>
            <template v-if="!status.enabled">
              <p class="leading-6">
                确保机器人已经加入目标群。回调验证通过后生成指令，在该群 @
                机器人并发送该指令。机器人不会回复。回到这里读取群标识，核对并保存后再开启。
              </p>
              <div class="flex flex-wrap gap-3">
                <button
                  type="button"
                  class="secondary"
                  :disabled="!status.has_secret || changed"
                  @click="bind"
                >
                  生成绑定指令
                </button>
                <button
                  type="button"
                  class="secondary"
                  :disabled="!status.has_secret || changed"
                  @click="refresh"
                >
                  读取待绑定群
                </button>
              </div>
              <div v-if="command" class="space-y-1 rounded-lg bg-indigo-50 p-3 text-indigo-900">
                <p>请在 10 分钟内发送，指令仅一次有效</p>
                <code class="select-all break-all">{{ command }}</code>
                <button type="button" class="ml-3 underline" @click="copy(command)">
                  复制指令
                </button>
              </div>
              <button
                v-if="status.candidate"
                type="button"
                :disabled="!hasCredentials"
                class="block break-all rounded-lg bg-emerald-50 p-3 text-left text-emerald-900"
                @click="group = status.candidate"
              >
                使用待绑定群 {{ status.candidate }}
              </button>
            </template>
            <label class="block"
              >测试群 OpenID
              <input
                v-model.trim="group"
                class="field font-mono"
                placeholder="可通过绑定指令获取，请勿填写数字群号"
                maxlength="128"
                pattern="[a-zA-Z0-9_\-]{8,128}"
                :disabled="!hasCredentials || status.enabled"
              />
            </label>
            <div class="flex flex-wrap items-center gap-3">
              <button
                v-if="!status.enabled && hasCredentials"
                type="submit"
                class="secondary"
                :disabled="!canSave"
              >
                保存测试群
              </button>
              <button
                type="button"
                class="primary"
                :disabled="changed || !status.has_secret || !status.group_openid"
                @click="toggle"
              >
                {{ status.enabled ? '关闭群回复' : '开启群回复' }}
              </button>
              <button v-if="status.has_secret" type="button" class="text-red-700" @click="clear">
                清除配置
              </button>
            </div>
          </section>
        </fieldset>
      </form>
    </div>
  </div>
</template>

<style scoped>
.field {
  display: block;
  width: 100%;
  margin-top: 0.375rem;
  border-radius: 0.625rem;
  border: 1px solid #cbd5e1;
  padding: 0.625rem 0.75rem;
  font-size: 1rem;
}
.field:focus {
  outline: 2px solid #818cf8;
}
.primary,
.secondary {
  border-radius: 0.625rem;
  padding: 0.625rem 1rem;
  font-weight: 500;
}
.primary {
  background: #4338ca;
  color: white;
}
.secondary {
  border: 1px solid #cbd5e1;
  color: #334155;
}
button:disabled,
input:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
</style>
