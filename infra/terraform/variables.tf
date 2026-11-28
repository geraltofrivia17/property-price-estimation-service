variable "region" {
  description = "AWS region"
  type        = string
  default     = "eu-west-2" # London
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
  description = "Lambda memory (CPU scales with it)"
  type        = number
  default     = 2048
}

variable "reserved_concurrency" {
  description = "Upper limit on concurrent executions, as a cost guard; -1 for no reservation (new accounts may not allow one)"
  type        = number
  default     = -1
}
