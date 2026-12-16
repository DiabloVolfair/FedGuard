output "url" {
  description = "Dashboard and bank portal"
  value       = "https://${local.domain}"
}

output "public_ip" {
  value = aws_eip.app.public_ip
}

output "instance_id" {
  value = aws_instance.app.id
}

output "bucket" {
  value = aws_s3_bucket.main.id
}

output "region" {
  value = var.region
}

output "github_variables" {
  description = "Add these in GitHub: repo Settings > Secrets and variables > Actions > Variables"
  value = {
    AWS_ROLE_ARN   = aws_iam_role.github_deploy.arn
    AWS_REGION     = var.region
    FG_BUCKET      = aws_s3_bucket.main.id
    FG_ECR_REPO    = aws_ecr_repository.app.repository_url
    FG_INSTANCE_ID = aws_instance.app.id
  }
}

output "admin_password" {
  description = "Dashboard login for 'admin' (terraform output -raw admin_password)"
  value       = random_password.admin.result
  sensitive   = true
}

output "bank_password" {
  description = "Login for bank1..bank5 (terraform output -raw bank_password)"
  value       = random_password.bank.result
  sensitive   = true
}

output "monthly_cost_estimate" {
  value = "About $2.50 a day while it runs (EC2 ${var.instance_type} + RDS ${var.db_instance_class} + IP + disk). terraform destroy stops all charges."
}
