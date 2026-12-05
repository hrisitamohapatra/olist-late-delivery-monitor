import type { ReactNode } from 'react';

interface PanelProps {
  id?: string;
  title: string;
  note?: ReactNode;
  children: ReactNode;
}

/** A titled section with an optional explanatory note underneath. */
export function Panel({ id, title, note, children }: PanelProps) {
  return (
    <section className="panel" {...(id === undefined ? {} : { id })}>
      <h2>{title}</h2>
      {note === undefined ? null : <p className="panel-note">{note}</p>}
      {children}
    </section>
  );
}

/**
 * A highlighted caveat block.
 *
 * Used for the things a reader must not miss: that the costs behind the
 * threshold are invented, and that the model is miscalibrated. These travel
 * with the numbers rather than living only in the README, for the same
 * reason the API attaches them to every prediction.
 */
export function Caveat({
  title,
  children,
}: {
  title?: string;
  children: ReactNode;
}) {
  return (
    <div className="caveat">
      {title === undefined ? null : <strong>{title}</strong>}
      {children}
    </div>
  );
}
