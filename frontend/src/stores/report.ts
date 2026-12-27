import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { ReportMeasurement, ReportResponse } from '../types'
import { useLatestRequest } from '../composables/useLatestRequest'
import {
  analyzeReport,
  cancelReport,
  confirmReportMeasurements,
  deleteReport,
  getReport,
  listReports,
  retryReport,
  uploadReport,
} from '../api/report'

export const useReportStore = defineStore('reports', () => {
  const reports = ref<ReportResponse[]>([])
  const current = ref<ReportResponse | null>(null)
  const { loading, error, run, invalidate } = useLatestRequest('报告操作失败，请重试')

  function show(value: ReportResponse) {
    current.value = value
  }

  function loadList() {
    current.value = null
    return run(listReports, (items) => {
      reports.value = items
    })
  }

  function load(reportId: string, refresh = false) {
    if (!refresh || current.value?.report_id !== reportId) current.value = null
    return run(() => getReport(reportId), show, refresh)
  }

  async function upload(file: File, type: 'lab_report' | 'physical_exam' | 'other') {
    if (loading.value) return
    return run(
      () => uploadReport(file, type),
      (uploaded) => {
        show(uploaded)
        reports.value.unshift(uploaded)
      },
    )
  }

  function confirm(measurements: ReportMeasurement[]) {
    const id = current.value?.report_id
    if (!id || loading.value) return
    return run(() => confirmReportMeasurements(id, measurements), show)
  }

  function retry() {
    const report = current.value
    if (!report || loading.value) return
    const action = report.status === 'uploaded' ? analyzeReport : retryReport
    return run(() => action(report.report_id), show)
  }

  async function remove(reportId: string) {
    if (loading.value) return false
    const deleted = await run(
      async () => {
        await deleteReport(reportId)
        return true
      },
      () => {
        reports.value = reports.value.filter((item) => item.report_id !== reportId)
        if (current.value?.report_id === reportId) current.value = null
      },
    )
    return !!deleted
  }

  function cancel() {
    const id = current.value?.report_id
    if (!id || loading.value) return
    return run(() => cancelReport(id), show)
  }

  return {
    reports,
    current,
    loading,
    error,
    loadList,
    load,
    upload,
    confirm,
    retry,
    remove,
    cancel,
    invalidate,
  }
})
