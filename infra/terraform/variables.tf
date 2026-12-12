variable "region" {
  description = "AWS region"
  type        = string
  default     = "eu-north-1" # the region of the AWS project
}

variable "project" {
  description = "Name prefix for every resource"
  type        = string
  default     = "property-price"
}

variable "github_repository" {
  description = "owner/name of the GitHub repository allowed to deploy"
  type        = string
  default     = "geraltofrivia17/property-price-estimation-service"
}

# Repositories created after 15 July 2026 receive OIDC tokens whose subject carries the owner and
# repository IDs (repo:owner@id/name@id:...). The IDs never change, so a deleted and re-created
# repository with the same name cannot assume the role. Both are shown under the repository's
# Settings > Actions > OIDC.
variable "github_owner_id" {
  description = "Numeric ID of the GitHub account that owns the repository"
  type        = string
  default     = "146776184"
}

variable "github_repository_id" {
  description = "Numeric ID of the GitHub repository"
  type        = string
  default     = "1475523424"
}

variable "image_tag" {
  description = "Image tag in ECR for the first creation of the function; empty until an image is pushed"
  type        = string
  default     = ""
}

variable "alert_email" {
  description = "Email address for budget and error alerts (set in terraform.tfvars, not committed)"
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly cost budget; alerts at 80% of actual and 100% of forecast spend"
  type        = number
  default     = 5
}

variable "memory_mb" {
  description = "Lambda memory; vCPUs scale with it and the explanation runs over all of them. New accounts are capped at 3008 MB; up to 10240 MB once AWS lifts the cap"
  type        = number
  default     = 3008
}

variable "timeout_s" {
  description = "Lambda timeout; the first request in a new instance loads the model bundle"
  type        = number
  default     = 120
}

variable "reserved_concurrency" {
  description = "Upper limit on concurrent executions, as a cost guard; -1 for no reservation (new accounts may not allow one)"
  type        = number
  default     = -1
}

variable "warm_up_minutes" {
  description = "Minutes between scheduled warm-up calls that keep one instance loaded; 0 turns the warm-up off"
  type        = number
  default     = 5
}
