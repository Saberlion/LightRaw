import { hapTasks } from '@ohos/hvigor-ohos-plugin';
import { hvigor, HvigorPlugin, HvigorNode, HvigorTask } from '@ohos/hvigor';
import { execFileSync } from 'child_process';
import { resolve } from 'path';

export default {
  system: hapTasks,  /* Built-in plugin of Hvigor. It cannot be modified. */
  plugins:[tauriPlugin()]         /* Custom plugin to extend the functionality of Hvigor. */
}

function tauriPlugin(): HvigorPlugin {
  return {
    pluginId: 'tauri',
    apply(node: HvigorNode) {
      const buildRustCode = () => {
        const properties = hvigor.getParameter().getProperties();
        const target = properties.target || "aarch64";
        // 2026-11-30: the vanilla `tauri ohos init` template invokes the
        // script with NO build-mode flag, so dev_eco_studio_script always
        // resolves Profile::Debug and validates target/<triple>/DEBUG/
        // liblightraw.so - which does not exist after a `cargo clean` of a
        // release-only checkout ("failed to read library", hvigor 00308018;
        // it only passed before because stale debug builds happened to sit
        // there). build-ohos.ps1 exports LIGHTRAW_BUILD_MODE=release for
        // -Release runs; the flag also lets the script build with the right
        // profile on its own instead of relying on the `--`-passthrough args.
        const args = ["tauri", "ohos", "dev-eco-studio-script", "--target", target.toString()];
        if (process.env.LIGHTRAW_BUILD_MODE === "release") {
          args.push("--release");
        }
        execFileSync(`cargo`,
          args, {
          cwd: resolve(__dirname, "../../../"),
          stdio: "inherit",
        });
      }

      node.getTaskByName('default@ConfigureCmake')!.afterRun(buildRustCode);
    }
  }
}
