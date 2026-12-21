# Publishing a release

Upload the source via Git. Then attach the wheel and source distribution to a GitHub Release. Don't upload the working directory through the browser.

The way to do this is to have a branch for the release (e.g. release-1.2.3) and only publish when the checks on that commit's release pass. The checks on an earlier version's release do not imply that a new release is OK.

## 1. Prepare the source

Update the version number in `studio_version.py` and `CITATION.cff`, and then add a entry in `CHANGELOG.md` for the new version (if this is a new version, i.e. not a replacement of an already tagged version). Do not replace existing tags or their associated assets.

```powershell
git status --short
git diff --check
python -m studio_cli check
git diff --stat
```

Check out what files have been staged and what changes you are about to commit. The model weights, adapters, account databases, exports, configuration, vectors, logs, and runs are not under Git control. The `paper/datasets` directory contains some attributed example fixtures.

## 2. Build and validate

Start with a clean, committed checkout. The release audit will require that both distributions be based on that same checkout.

```powershell
python -m pip install build
python -m build
python scripts/verify_release.py --write
python scripts/verify_release.py
python scripts/verify_release.py --history
```

The audit will write `dist/SHA256SUMS.txt` and `dist/release.json`. The latter will associate the two artifacts with this particular source commit and tree. Keep the old versions with their original names.

If you want to keep the old release's metadata, you can do the build with `--outdir dist/release-0.3.4` and then the audit with `--dist dist/release-0.3.4`, and use that directory as the basis for all the other asset paths. If you tested a candidate before making a change to the source, then that candidate is stale and you'll need to rebuild it. Both kinds of audit (the ones that check out the code and the separate history scan) require that you have a clean checkout, except for the separate history scan. The pattern scans are helpful, but of course they don't prove that there's not some other secret or private text fragment hidden away somewhere.

## 3. Push a release branch and review it

For this release, use `release/0.3.4` and tag `v0.3.4`.

```powershell
$Repo = 'SummusStuprator/persona-activation-studio'
git push -u origin release/0.3.4
gh pr create --repo $Repo --base main --head release/0.3.4 --title 'Release 0.3.4' --body-file docs/releases/0.3.4.md
gh run list --repo $Repo --branch release/0.3.4
gh pr checks --repo $Repo --watch
```

Rather than creating a new release pull request, you can reuse an existing one. The `Release gate` check requires that all six of the Windows/Linux Python package jobs and the Linux CPU-native job pass (CUDA results are reported separately in `docs/READINESS.md`).

The workflow is triggered by pushes to `release/**` and by pull requests targeting `main`. It waits for the gate on the release commit before allowing the merge or publication.

To merge, perform a merge commit (keeping the tested release commit), then fetch and fast-forward your local `main`. Don't use force push, `git push --all`, or `git push --tags`.

## 4. Tag the tested commit

Read the commit from `dist/release.json`. If there is already a matching tag, reuse it. Having a mismatched tag is an error.

```powershell
$Release = Get-Content dist/release.json -Raw | ConvertFrom-Json
git rev-parse HEAD
git tag -a v0.3.4 $Release.commit -m 'Persona Activation Studio 0.3.4'
git push origin refs/tags/v0.3.4
```

The tag should resolve to the `$Release.commit` and that commit should be reachable from `origin/main` after the merge. The tested artifacts from the workflow are kept for 14 days under `release-assets-COMMIT`; be sure to download them before they are no longer available if you're using the CI built files.

## 5. Upload a draft release

Use the files that correspond to the validated manifest rather than `dist/*`.

```powershell
gh release create v0.3.4 --repo $Repo --verify-tag --draft --title 'Persona Activation Studio 0.3.4' --notes-file docs/releases/0.3.4.md dist/persona_activation_studio-0.3.4-py3-none-any.whl dist/persona_activation_studio-0.3.4.tar.gz dist/SHA256SUMS.txt dist/release.json
gh release view v0.3.4 --repo $Repo --web
```

Look at the tag, the source commit, the notes and the four attachments. Download the attachments into some new folder and then compare their SHA-256 hashes with `SHA256SUMS.txt`. Don't use `--clobber` to replace an already published asset.

## 6. Publish

Making the source public and publishing the release are two different steps. You can make the source public via the repository's **Settings**, under the **General** section, in the **Danger Zone**, by choosing **Change repository visibility**. Be sure to check all the branches and history that will be made public.

To actually change the visibility, you should first update your view of remote refs by doing `git fetch origin --prune --tags`. Then you can run `python scripts/verify_release.py --history` again. You should also look through all the branches and tags, as well as any issues, pull requests and release attachments in the repository that would become visible. The scan of local history does not look at remote-only refs, nor does it look at GitHub discussions. It also does not have the ability to authorize a rewrite of history.

Publish the reviewed draft:

```powershell
gh release edit v0.3.4 --repo $Repo --draft=false --latest
```

In a signed-out web browser, go to the public repository and release. In a new virtual environment, install the downloaded wheel, run `studio init` and `studio check`, and then (after saving the output) remove the temporary environment.

## Repository settings

The `main` branch should be protected via pull requests and the `Release gate` (and other required gates); force pushes and deletion should be blocked. Workflow permissions should generally be read-only. Untrusted pull requests should be tested on GitHub-hosted runners. Actions should be pinned to a full commit SHA; Dependabot can be used to propose weekly updates to actions. Where available, you should also enable dependency alerts, secret scanning, push protection and private vulnerability reporting. Tag updates should be restricted and, once all draft assets are attached, releases should be made immutable.

Don't include in this source repository any generated experiment data, nor ML checkpoints. If you have datasets and/or adapters to publish, do that separately, along with their licenses and other evaluation metadata. If you also want to publish to PyPI, that should be a separate concern - and if you're adding PyPI distribution, consider using Trusted Publishing rather than an evergreen upload token.
