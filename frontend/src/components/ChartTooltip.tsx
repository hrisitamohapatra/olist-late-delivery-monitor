/**
 * A shared tooltip for the Recharts charts.
 *
 * Recharts' default tooltip renders with its own inline styles, which ignore
 * this dashboard's CSS variables and come out light-on-light against the
 * dark panels. This replaces it with one that uses the same vocabulary as
 * the tables.
 *
 * It also enforces the project's rule about absent values: a null metric
 * shows as "not measured", never as 0.
 */

import { NOT_MEASURED } from '../lib/format';

interface TooltipPayloadEntry {
  name?: string | number;
  value?: string | number | null;
  color?: string;
  dataKey?: string | number;
}

interface ChartTooltipProps {
  active?: boolean;
  label?: string | number;
  payload?: TooltipPayloadEntry[];
  /** Formats each value; defaults to three decimals for numbers. */
  format?: (value: number) => string;
}

export function ChartTooltip({
  active,
  label,
  payload,
  format,
}: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;

  const render = (value: string | number | null | undefined): string => {
    if (value === null || value === undefined) return NOT_MEASURED;
    if (typeof value === 'number') {
      return format ? format(value) : value.toFixed(3);
    }
    return value;
  };

  return (
    <div className="chart-tooltip">
      <strong>{label}</strong>
      {payload.map((entry, index) => (
        <div
          className="row"
          key={`${String(entry.dataKey ?? index)}`}
          style={entry.color === undefined ? {} : { color: entry.color }}
        >
          {entry.name ?? entry.dataKey}: {render(entry.value)}
        </div>
      ))}
    </div>
  );
}
