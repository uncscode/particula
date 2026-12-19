---
name: setup-data-sources
description: "Configure desktop or batch credentials for Particula archive downloads from ARM, ESA EarthCARE, NASA Earthdata or Copernicus ADS. Use for first login, token replacement, credential-source checks, or account setup."
---

# Set up archive access

Start with the provider the user selected. Locate the matching Particula docs using `python -m particula_docs` in their environment. The shared installation guide is `guide/data-model/measurements.md`. Verify that `particula-data --help` includes the requested command. Older installations may predate archive support.

| Account | Browser setup | Batch credential variables |
| --- | --- | --- |
| ARM | Sign in to [ARM Live](https://armlive.svcs.arm.gov/) for the username and access token. | `PARTICULA_ARM_USERNAME` and `PARTICULA_ARM_TOKEN` |
| EarthCARE | Use EO Sign In to [join the EarthCARE MAAP Collaborative Environment](https://portal.maap.eo.esa.int/earthcare/join-collaborative-environment/). Wait for admission, then generate the offline token and [exchange it](https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html) for an access token. | `PARTICULA_EARTHCARE_TOKEN` (short-lived `access_token` only) |
| Earthdata | In the [Earthdata Login](https://urs.earthdata.nasa.gov/) profile, generate or show a user token. | `PARTICULA_EARTHDATA_TOKEN` |
| Copernicus ADS | Sign in to [ADS](https://ads.atmosphere.copernicus.eu/how-to-api) and copy the personal access token. The user reviews the selected dataset's terms on its download tab. | `PARTICULA_COPERNICUS_TOKEN` |

For EarthCARE, follow `guide/data-sources/earthcare.md`. Catalog searches are public. For SFTP, use the guide’s separate [JAXA G-Portal account and SSH key](https://www.gportal.jaxa.jp/information/support?lang=en) instructions. Keep the private key with the user. Skip Particula login and receipt verification for this route. Check local hashes and read the original filenames against the saved ESA selection.

For desktop storage, check whether the selected environment already has `auth`. The full profile includes it. If needed, follow `../../references/local-setup.md` to add just `auth` to the installed release. For a selected checkout, use `python -m pip install -e ".[auth]"` from its root. Configure accounts only on request. Open the chosen provider's setup page in the user's browser. The user handles sign-in, consent and token copying.

Desktop persistence uses the Particula `auth` extra and the user's OS credential store. Launch `particula-data login PROVIDER` in the user's own terminal. Have the user paste with their terminal’s paste command and press Enter. The prompt stays blank during entry. After the saved message, closing the window is safe. For an empty paste, rerun login. Keep the token out of chat, command arguments, screenshots and logs.

Use `particula-data status PROVIDER` in a fresh process to identify the credential source. Environment tokens take precedence. For a requested end-to-end check, use the provider's guide, download one bounded selection and run `particula-data verify FILE`. Distinguish a stored credential from a successful protected request. Repeating login replaces the local token. Logout removes the stored entry; revocation belongs to the provider account.
