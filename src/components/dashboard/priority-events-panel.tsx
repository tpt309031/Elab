"use client";

import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { formatDate, formatPercent, formatSignedPercent } from "@/lib/format";
import type { PriorityTask, ResearchArtifact } from "@/lib/types";

function taskName(task: PriorityTask): string {
  if (task.family === "pivot") return `Pivot ${task.direction} · next ${task.window}D`;
  const name = task.family === "trend" ? `${task.direction === "up" ? "Up" : "Down"}trend` : task.direction === "up" ? "Pump" : "Dump";
  return `${name} >${formatPercent(task.threshold, 0)} · ${task.window}D`;
}

export function PriorityEventsPanel({ events, compact = false }: { events: ResearchArtifact["priority_events"]; compact?: boolean }) {
  const [taskKey, setTaskKey] = useState("move-up-1d");
  const [source, setSource] = useState<"walk-forward" | "official">("walk-forward");
  if (!events) return null;
  const alerts = events.next.filter((row) => row.alert);
  const visible = compact ? alerts : events.next;
  const tasks = new Map(events.tasks.map((task) => [task.key, task]));
  const metrics = events.metrics.filter((row) => row.task === taskKey && row.source === source);
  const recent = compact ? [] : events.official.filter((row) => row.task === taskKey)
    .slice().sort((a, b) => b.date.localeCompare(a.date)).slice(0, 7);
  return (
    <Card>
      <CardHeader>
        <p className="eyebrow">Forward-only research</p>
        <CardTitle className="text-base">Priority events</CardTitle>
        <p className="text-xs text-muted-foreground">Large moves, reversal pivots and sustained trends. Alerts are separate from daily grades and trade decisions.</p>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-xs text-muted-foreground">
          {events.next[0] ? `Target: ${formatDate(events.next[0].date)} UTC · ${alerts.length} of ${events.next.length} alerts` : "No new event forecast published."}
        </p>
        {compact && !alerts.length && events.next.length > 0 && <p className="text-sm">No priority event crossed its alert threshold. See Event Lab for all probabilities.</p>}
        {visible.length > 0 && <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {visible.map((row) => {
            const task = tasks.get(row.task);
            return <div key={row.id} className={row.alert ? "border border-primary/60 bg-primary/5 p-3" : "border border-border p-3"}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-medium">{task ? taskName(task) : row.task}</h3>
                <Badge variant={row.alert ? "default" : "outline"}>{row.alert ? "Alert" : !row.alert_evidence[row.model]?.alert_allowed ? "Research only" : row.alert_threshold == null ? "Alert disabled" : "Below threshold"}</Badge>
              </div>
              <p className="mt-2 font-mono text-lg">{formatPercent(row.probability)} <span className="text-xs text-muted-foreground">vs {formatPercent(row.base_probability)} base</span></p>
              <p className="text-xs text-muted-foreground">{row.model}{row.model === "Base rate" ? " · no model selected over baseline" : ""}</p>
              {!compact && <p className="mt-1 text-[11px] text-muted-foreground">Live selection: {row.live_selection_samples} non-overlapping grades · OOS alert evidence: {row.alert_evidence[row.model]?.oos_hits ?? 0}/{row.alert_evidence[row.model]?.oos_alerts ?? 0} hits</p>}
            </div>;
          })}
        </div>}
        {!compact && <>
          <div className="flex flex-wrap gap-2">
            <Select value={taskKey} onValueChange={setTaskKey}>
              <SelectTrigger aria-label="Priority event type"><SelectValue /></SelectTrigger>
              <SelectContent>{events.tasks.map((task) => <SelectItem key={task.key} value={task.key}>{taskName(task)}</SelectItem>)}</SelectContent>
            </Select>
            <Select value={source} onValueChange={(value) => setSource(value as typeof source)}>
              <SelectTrigger aria-label="Evaluation source"><SelectValue /></SelectTrigger>
              <SelectContent><SelectItem value="walk-forward">Walk-forward</SelectItem><SelectItem value="official">Published only</SelectItem></SelectContent>
            </Select>
          </div>
          {metrics.length ? <div className="overflow-x-auto">
            <Table>
              <TableHeader><TableRow>{["Model", "Windows / events", "Precision", "Recall", "False / missed", "AP / base", "Brier skill", "Lead"].map((label) => <TableHead key={label}>{label}</TableHead>)}</TableRow></TableHeader>
              <TableBody>{metrics.map((row) => <TableRow key={row.model}>
                <TableCell>{row.model}</TableCell><TableCell>{row.samples} / {row.events}</TableCell>
                <TableCell>{formatPercent(row.precision)}</TableCell><TableCell>{formatPercent(row.recall)}</TableCell>
                <TableCell>{row.false_alarms} / {row.missed}</TableCell>
                <TableCell>{formatPercent(row.average_precision)} / {formatPercent(row.base_rate)}</TableCell>
                <TableCell>{formatSignedPercent(row.brier_skill)}</TableCell>
                <TableCell>{row.median_lead_days == null ? "—" : `${row.median_lead_days.toFixed(1)}d`}</TableCell>
              </TableRow>)}</TableBody>
            </Table>
          </div> : <p className="text-sm text-muted-foreground">No mature outcomes available for this selection yet.</p>}
          {recent.some((row) => row.status) && <ul className="flex flex-wrap gap-2 text-xs" aria-label="Recent published event grades">
            {recent.filter((row) => row.status).map((row) => <li key={row.id} className="border border-border p-2">{formatDate(row.date)}: {row.status}{row.event_date && ` · event ${formatDate(row.event_date)}`}</li>)}
          </ul>}
          <p className="text-xs leading-relaxed text-muted-foreground">Pivot: strict 5-before / 5-after close extremum, within the next three sessions. Trend: endpoint return plus path efficiency of at least 50%. Scores count rolling target windows, which can overlap. No validated ETF release time means no ETF input. Index/Astro backtests with imputed availability remain research-only.</p>
        </>}
      </CardContent>
    </Card>
  );
}
