output "ecr_repository_url" {
  value = aws_ecr_repository.service.repository_url
}

output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}

output "deploy_role_arn" {
  description = "Set as the AWS_DEPLOY_ROLE_ARN variable of the GitHub production environment"
  value       = aws_iam_role.deploy.arn
}

output "service_url" {
  value = length(aws_lambda_function_url.service) > 0 ? aws_lambda_function_url.service[0].function_url : "not created yet: push an image and set image_tag"
}
