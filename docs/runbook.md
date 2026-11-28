# Runbook

Commands run from the repository folder with the project environment active
(`.venv\Scripts\Activate.ps1` on Windows). Heavy steps need about 16 GB of RAM.

## Monthly refresh

HM Land Registry updates the Price Paid complete file around the 20th working day of each month.

| Step | Command | Output |
|---|---|---|
| 1. Download | `python -m property_price download --force` | `data/raw/pp-complete.csv`, SHA-256 in `outputs/data_manifest.csv` |
| 2. Stage and check | `python -m property_price build` | stops if any data check fails |
| 3. Certificates (when a new EPC release is out) | `python -m property_price epc` then `match` | `outputs/epc_profile.csv`, `outputs/epc_match_by_year.csv` |
| 4. Postcodes (quarterly ONSPD release) | `python -m property_price geo` | `outputs/geo_coverage.csv` |
| 5. Modelling table | `python -m property_price base` | `data/warehouse/model_base.parquet` |
| 6. Monitor the current champion | `python -m property_price monitor --bundle models/<champion>` | `outputs/monitoring/<champion>/` |
| 7. Train | `python -m property_price train` | `models/<version>/` |
| 8. Register and gate | `python -m property_price register` | `outputs/promotion.json`; `models/CHAMPION` updated only if the gate passes |
| 9. Package | `python -m property_price package` | `models/<version>.tar.gz` |
| 10. Upload | see below | bundle in S3 |
| 11. Deploy | GitHub > Actions > deploy > Run workflow | live service on the new bundle (each new instance fetches it from S3 on its first request) |

The backtest (`backtest --stage headline`) is rerun only when the model settings or features
change; `register` refuses a bundle whose settings differ from the backtested ones.

Upload (AWS CLI signed in with `aws login --profile property-price`):

```powershell
$v = (Get-Content models\CHAMPION).Trim()
aws s3 cp "models\$v.tar.gz" "s3://<artifacts bucket>/bundles/$v.tar.gz" --profile property-price
aws s3 cp models\CHAMPION "s3://<artifacts bucket>/bundles/CHAMPION" --profile property-price
```

## Monitoring status

`monitor` writes `report.json` with a status:

- **ok**: nothing to do.
- **watch**: an input or the prediction has drifted (PSI 0.1 to 0.25) in a month with enough
  sales. Check `drift.csv` for which one; retrain at the next monthly refresh.
- **alert**: error is more than 3 points above the headline backtest, range coverage is below
  72%, or PSI is above 0.25. Retrain now; if the new bundle fails the gate, investigate before
  deploying (a data change upstream is the usual cause).

Months with fewer than 2,000 sales are reported but not judged: the latest months are still
being registered.

New builds are registered later than other sales, so the newest months contain almost none
(`new_build_pct` in `performance.csv`) and `psi_new_build` rises even when nothing has changed in
the market. When that is the only flag and error and coverage are on target, record it and take
no action.

## Rollback

The deploy workflow restores the previous image automatically if its live check fails. To roll
back by hand to any earlier image:

```powershell
aws lambda update-function-code --function-name property-price-service --image-uri <ECR uri:tag>
```

ECR keeps the last five images. Older bundles stay in S3 (versioned, 30 days for overwritten
objects) and in the MLflow registry.

## First-time AWS setup

The account is an AWS project (new AWS experience, owned by an AWS Builder ID with MFA). It works
in one region, `eu-north-1`, and the command line signs in with temporary credentials from
`aws login` (AWS CLI 2.32 or newer); no access keys are created.

1. Sign the CLI in: `aws configure set region eu-north-1 --profile property-price`, then
   `aws login --profile property-price` and choose the project in the browser. Credentials last up
   to 12 hours; run `aws login` again to renew them.
2. Give Terraform the session: in PowerShell,
   `Invoke-Expression (aws configure export-credentials --profile property-price --format powershell | Out-String)`.
3. `cd infra/terraform`, copy `terraform.tfvars.example` to `terraform.tfvars` and set
   `alert_email`. For a different repository also set `github_repository`, `github_owner_id` and
   `github_repository_id`: the IDs are in the repository's Settings > Actions > OIDC ("Default
   subject claim prefix"). Repositories created after 15 July 2026 put them in the OIDC subject,
   and the deploy role trusts only that exact subject.
4. `terraform init`, `terraform plan -out tfplan`, read the plan, then `terraform apply tfplan`.
   This creates the ECR repository, the artifacts bucket, the GitHub deploy role, the budget and
   the alert topic. Confirm the subscription email.
5. In GitHub, create the environment `production` with variables `AWS_REGION` (`eu-north-1`),
   `AWS_DEPLOY_ROLE_ARN`, `ARTIFACTS_BUCKET` and `ECR_REPOSITORY` from the Terraform outputs.
6. Upload the champion bundle (above) and run the deploy workflow. The first run pushes the image
   and reports its tag.
7. `terraform apply -var image_tag=<tag>` creates the function, its URL and the alarms.
8. Run the deploy workflow again; it checks the live service.

## Costs

The service runs on Lambda with a function URL; images are in ECR and bundles in S3. The budget
in `infra/terraform/alerts.tf` emails at 80% of actual and 100% of forecast monthly spend.
`terraform destroy` removes everything (empty the bucket and the repository first).
