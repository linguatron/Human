/** Entry point of the page: the loading screen comes alive first, then the atlas itself is fetched. */
import { loadingScreen } from './ui/loading';

const loading = loadingScreen();
import('./main').catch((e) => {
  console.error(e);
  loading.fail(`Не удалось запустить: ${String((e as Error)?.message ?? e)}`);
});
