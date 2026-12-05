import { HealthBar } from './sections/HealthBar';
import { ModelSection } from './sections/ModelSection';
import { DriftSection } from './sections/DriftSection';
import { MonitoringSection } from './sections/MonitoringSection';
import { PredictSection } from './sections/PredictSection';
import { API_BASE_URL } from './api/client';

/**
 * The dashboard.
 *
 * Ordered the way the question is actually asked: is the service up, what is
 * the model, has the data changed, did performance hold, and finally let me
 * try one order myself.
 *
 * Every number rendered anywhere below comes from the API. Nothing is
 * hard-coded, which is the frontend's half of the project rule that no
 * figure may be invented - re-run the training or the replay and this
 * dashboard changes with it, because there is no second copy of any result.
 */
export function App() {
  return (
    <div className="app">
      <header className="app-header">
        <h1>Olist late-delivery monitor</h1>
        <p>
          A model that predicts, at the moment of purchase, whether an order
          will arrive after its promised date - and the monitoring that says
          whether it still works. Built on the Brazilian E-Commerce Public
          Dataset by Olist. Educational and non-commercial.
        </p>
        <nav className="app-nav">
          <a href="#model">The model</a>
          <a href="#drift">Data drift</a>
          <a href="#monitoring">Performance and verdicts</a>
          <a href="#predict">Score an order</a>
        </nav>
      </header>

      <HealthBar />
      <ModelSection />
      <DriftSection />
      <MonitoringSection />
      <PredictSection />

      <footer className="app-footer">
        <p>
          Data: Brazilian E-Commerce Public Dataset by Olist, licensed{' '}
          <a
            href="https://creativecommons.org/licenses/by-nc-sa/4.0/"
            rel="noreferrer noopener"
            target="_blank"
          >
            CC BY-NC-SA 4.0
          </a>
          . No row-level data from that dataset is shown here or committed to
          this repository: every figure on this page is an aggregate.
        </p>
        <p>
          The decision threshold rests on assumed placeholder costs, not
          measured ones. This project is containerized with CI; it is not
          deployed. Reading the API at <code>{API_BASE_URL}</code>.
        </p>
      </footer>
    </div>
  );
}
