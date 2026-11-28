# Email alerts: cost budget, service errors and throttling.
resource "aws_sns_topic" "alerts" {
  name = "${var.project}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email # the address must confirm the subscription email
}

resource "aws_budgets_budget" "monthly" {
  name         = "${var.project}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}

resource "aws_cloudwatch_metric_alarm" "errors" {
  count               = length(aws_lambda_function.service)
  alarm_name          = "${var.project}-service-errors"
  alarm_description   = "Service returned errors (function errors) in 5 minutes"
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.service[0].function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 5
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "throttles" {
  count               = length(aws_lambda_function.service)
  alarm_name          = "${var.project}-service-throttles"
  alarm_description   = "Requests were throttled in 5 minutes"
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  dimensions          = { FunctionName = aws_lambda_function.service[0].function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

# Estimate latency from the service's own log line (bundle loading on a cold start is logged
# separately), so the alarm measures answers to users rather than Lambda start-up.
resource "aws_cloudwatch_log_metric_filter" "estimate_latency" {
  count          = length(aws_lambda_function.service)
  name           = "${var.project}-estimate-latency"
  log_group_name = aws_cloudwatch_log_group.service.name
  pattern        = "{ $.event = \"estimate\" }"
  metric_transformation {
    name      = "EstimateLatency"
    namespace = "PropertyPrice"
    value     = "$.latency_ms"
    unit      = "Milliseconds"
  }
}

resource "aws_cloudwatch_metric_alarm" "slow" {
  count               = length(aws_lambda_function.service)
  alarm_name          = "${var.project}-service-slow"
  alarm_description   = "95th percentile estimate latency above 5 seconds in three 5-minute periods (measured about 3 s with the explanation on 2 vCPUs)"
  namespace           = "PropertyPrice"
  metric_name         = "EstimateLatency"
  extended_statistic  = "p95"
  period              = 300
  evaluation_periods  = 3
  datapoints_to_alarm = 3
  threshold           = 5000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  depends_on          = [aws_cloudwatch_log_metric_filter.estimate_latency]
}
