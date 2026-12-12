# The FastAPI service on Lambda (container image with the Lambda Web Adapter), behind a public
# function URL. The function is created once an image exists (var.image_tag); later deployments
# update the image from GitHub Actions, so Terraform ignores changes to it. The image names its
# bundle version; each new instance fetches that bundle from the artifacts bucket into /tmp.

resource "aws_iam_role" "lambda" {
  name = "${var.project}-lambda"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "lambda_logs" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "lambda_bundles" {
  name = "read-bundles"
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject"]
      Resource = "${aws_s3_bucket.artifacts.arn}/bundles/*"
    }]
  })
}

resource "aws_cloudwatch_log_group" "service" {
  name              = "/aws/lambda/${var.project}-service"
  retention_in_days = 14
}

resource "aws_lambda_function" "service" {
  count                          = var.image_tag == "" ? 0 : 1
  function_name                  = "${var.project}-service"
  role                           = aws_iam_role.lambda.arn
  package_type                   = "Image"
  image_uri                      = "${aws_ecr_repository.service.repository_url}:${var.image_tag}"
  architectures                  = ["x86_64"]
  memory_size                    = var.memory_mb
  timeout                        = var.timeout_s
  reserved_concurrent_executions = var.reserved_concurrency
  ephemeral_storage {
    size = 1024 # packed bundle (185 MB) and its unpacked files (542 MB) in /tmp
  }
  environment {
    variables = {
      AWS_LWA_PORT                 = "8000"
      AWS_LWA_READINESS_CHECK_PATH = "/health"
      AWS_LWA_PASS_THROUGH_PATH    = "/events" # non-HTTP events, such as the warm-up schedule
      HOME                         = "/tmp"
      PROPERTY_PRICE_BUNDLE_BUCKET = aws_s3_bucket.artifacts.bucket
      PROPERTY_PRICE_BUNDLE_DIR    = "/tmp/bundles"
    }
  }
  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.service.name
  }
  lifecycle {
    ignore_changes = [image_uri]
  }
  depends_on = [aws_iam_role_policy_attachment.lambda_logs, aws_iam_role_policy.lambda_bundles]
}

resource "aws_lambda_function_url" "service" {
  count              = length(aws_lambda_function.service)
  function_name      = aws_lambda_function.service[0].function_name
  authorization_type = "NONE"
  cors {
    allow_origins = ["*"]
    allow_methods = ["GET", "POST"]
    allow_headers = ["content-type"]
    max_age       = 3600
  }
}

# Public function URLs need both permissions (AWS change from October 2025); the second is
# limited to calls that arrive through the function URL.
resource "aws_lambda_permission" "url_invoke" {
  count                  = length(aws_lambda_function.service)
  statement_id           = "PublicFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.service[0].function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "url_invoke_function" {
  count                    = length(aws_lambda_function.service)
  statement_id             = "PublicFunctionUrlInvokeFunction"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.service[0].function_name
  principal                = "*"
  invoked_via_function_url = true
}
