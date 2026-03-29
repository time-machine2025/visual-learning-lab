#!/bin/bash
# 快速GitHub推送脚本
# 使用方法: chmod +x push_to_github.sh && ./push_to_github.sh

echo "========================================="
echo "MNIST CNN - GitHub推送脚本"
echo "========================================="
echo ""
echo "这个脚本会帮你将项目推送到GitHub"
echo ""

# 检查git是否初始化
if [ ! -d ".git" ]; then
    echo "❌ 错误: git仓库未初始化"
    exit 1
fi

# 获取用户输入
read -p "请输入你的GitHub用户名: " GITHUB_USERNAME
read -p "请输入仓库名称 (默认: mnist-cnn): " REPO_NAME
REPO_NAME=${REPO_NAME:-mnist-cnn}

echo ""
echo "========================================="
echo "推送配置："
echo "  GitHub用户: $GITHUB_USERNAME"
echo "  仓库名称: $REPO_NAME"
echo "  仓库URL: https://github.com/$GITHUB_USERNAME/$REPO_NAME"
echo "========================================="
echo ""

# 检查远程仓库是否已存在
if git remote get-url origin > /dev/null 2>&1; then
    echo "⚠️  已检测到现有的远程仓库"
    read -p "是否覆盖? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        git remote remove origin
    else
        echo "❌ 已取消"
        exit 1
    fi
fi

# 添加远程仓库
echo "正在添加远程仓库..."
git remote add origin https://github.com/$GITHUB_USERNAME/$REPO_NAME.git

# 确保使用main分支
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$CURRENT_BRANCH" != "main" ]; then
    echo "正在重命名分支为 main..."
    git branch -M main
fi

# 推送到远程
echo "正在推送到GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 推送成功！"
    echo ""
    echo "你的仓库已在以下地址："
    echo "  https://github.com/$GITHUB_USERNAME/$REPO_NAME"
    echo ""
    echo "后续步骤："
    echo "1. 访问上述URL在GitHub上查看你的项目"
    echo "2. 可选：编辑仓库描述和添加topics"
    echo "3. 可选：配置GitHub Pages展示项目"
else
    echo ""
    echo "❌ 推送失败"
    echo "请检查："
    echo "1. GitHub用户名是否正确"
    echo "2. 你是否已上传SSH密钥或配置HTTPS凭证"
    echo "3. 仓库是否已在GitHub上创建 (https://github.com/new)"
    exit 1
fi
